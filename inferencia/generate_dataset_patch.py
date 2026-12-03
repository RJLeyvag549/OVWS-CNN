"""
inferencia/generate_dataset_patch.py

Generador de Dataset para PatchNet (OVWS, l=1) — Versión Paralela (CPU Multi-core).

PatchNet recibe la zona activa global de las 19 subaperturas (imagen única resizada
a out_resolution×out_resolution) y predice los offsets (Δy, Δx) de cada vórtice
respecto a sus posiciones de referencia (aberración = 0).

El espectro de aberraciones sigue la estadística de Kolmogorov: amplitudes gaussianas
ponderadas por (n+1)^(-11/6) por modo, con intensidad global scale_factor ~ U(turb_min, turb_max).

Nota de memoria: la propagación se implementa localmente en complex64 (en lugar de
complex128) para reducir el peak de RAM por worker de ~750 MB a ~400 MB, lo que
permite usar más workers sin modificar propagate_fourier_plane.py.

Uso:
    python inferencia/generate_dataset_patch.py
    python inferencia/generate_dataset_patch.py --samples 6000 --res 512 --workers 3
    python inferencia/generate_dataset_patch.py --turb_max 5.0 --prefix dataset_patch_6k

Guarda (en inferencia/):
    <prefix>.npz  con claves:
        train_images  (N_train, H, W)  float32
        train_targets (N_train, 19, 2) float32  [dy, dx] en píxeles globales
        val_images    (N_val,   H, W)  float32
        val_targets   (N_val,   19, 2) float32
        test_images   (N_test,  H, W)  float32
        test_targets  (N_test,  19, 2) float32
        crop_box      (4,)             [min_y, max_y, min_x, max_x]
        out_resolution scalar
"""

import os
import sys
import time
import numpy as np
import scipy.ndimage as ndi
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.apply_detector_noise import apply_detector_noise
from functions.zernike_noll import (
    zernike_noll_basis,
    zernike_noll_derivatives_cartesian,
    zernike_noll_radial_orders,
)


# ──────────────────────────────────────────────────────────────────────────────
# Propagación local en complex64.
# Equivalente a propagate_fourier_plane.py pero usa la mitad de RAM por worker.
# No modifica ni importa el script original.
# ──────────────────────────────────────────────────────────────────────────────
def _propagate(Uin, pad_factor):
    """
    Propaga campo óptico al plano de Fourier.
    Usa complex64 → peak ~142 MB por worker en lugar de ~285 MB (complex128).
    Retorna: If (float32, normalizada), Nx_pad, Ny_pad.
    """
    Ny0, Nx0 = Uin.shape
    Ny_pad = int(pad_factor * Ny0)
    Nx_pad = int(pad_factor * Nx0)

    Uin_pad = np.zeros((Ny_pad, Nx_pad), dtype=np.complex64)
    Uin_pad[:Ny0, :Nx0] = Uin.astype(np.complex64)

    Uf = np.fft.fftshift(np.fft.fft2(Uin_pad))
    del Uin_pad                                             # libera RAM de inmediato

    If = (Uf.real ** 2 + Uf.imag ** 2).astype(np.float32) # |Uf|² sin array complejo extra
    del Uf

    max_val = float(np.max(If))
    if max_val > 0:
        If /= max_val

    return If, Nx_pad, Ny_pad


# ──────────────────────────────────────────────────────────────────────────────
# Datos compartidos entre workers (inicializados una sola vez por proceso)
# ──────────────────────────────────────────────────────────────────────────────
_SHARED = {}


def _init_worker(ref_path):
    """Carga ref_data.npz y pre-computa Zgrid, A_cart, mode_decay y crop_box una sola vez por worker."""
    data = np.load(ref_path)
    ref_centroids = data['ref_centroids']
    cx_list       = data['cx_list']
    cy_list       = data['cy_list']
    idx_central   = int(data['idx_central'])
    Nsq           = int(data['Nsq'])
    px = float(data['px']); py = float(data['py'])
    nx = float(data['nx']); ny = float(data['ny']); s = float(data['s'])
    l  = int(data['l']) if 'l' in data else 1
    R  = int(data['R'])
    total_w    = float(data['total_w'])
    pad_factor = float(data['pad_factor'])

    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    phase_base, mask_total, _, _ = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    Rnorm = total_w / 2.0
    rho   = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Bases de Zernike pre-computadas en float32: (10, Nsq, Nsq)
    Zgrid_full = zernike_noll_basis(rho, theta)                        # (Nsq, Nsq, 10)
    Zgrid = np.transpose(Zgrid_full, (2, 0, 1)).astype(np.float32)     # (10, Nsq, Nsq)
    del Zgrid_full
    for m in range(10):
        Zgrid[m][rho > 1] = 0.0

    # Decaimiento espectral de Kolmogorov: sigma_m ∝ (n_m + 1)^(-11/6)
    radial_orders = zernike_noll_radial_orders(num_modes=10)
    mode_decay = np.zeros(10, dtype=np.float32)
    mode_decay[1:] = (radial_orders[1:] + 1.0) ** (-11.0 / 6.0)   # piston=0

    # Matriz analítica para Ground Truth cartesiano exacto
    A_cart = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)

    # ROI global fija: bounding box de ref_centroids + margen
    margin = 220
    min_y = max(0, int(np.min(ref_centroids[:, 0]) - margin))
    max_y = int(np.max(ref_centroids[:, 0]) + margin)
    min_x = max(0, int(np.min(ref_centroids[:, 1]) - margin))
    max_x = int(np.max(ref_centroids[:, 1]) + margin)

    _SHARED['phase_base']    = phase_base.astype(np.float32)
    _SHARED['mask_total']    = mask_total
    _SHARED['ref_centroids'] = ref_centroids
    _SHARED['A_cart']        = A_cart
    _SHARED['Zgrid']         = Zgrid
    _SHARED['mode_decay']    = mode_decay
    _SHARED['pad_factor']    = pad_factor
    _SHARED['crop_box']      = (min_y, max_y, min_x, max_x)


# ──────────────────────────────────────────────────────────────────────────────
# Worker: genera una muestra
# ──────────────────────────────────────────────────────────────────────────────
def _process_sample(args):
    """Genera una sola muestra: aberración Kolmogorov → imagen global resizada → offsets GT."""
    sample_seed, out_resolution, turb_min, turb_max, noise_ratio = args

    phase_base = _SHARED['phase_base']
    mask_total = _SHARED['mask_total']
    A_cart     = _SHARED['A_cart']
    Zgrid      = _SHARED['Zgrid']
    mode_decay = _SHARED['mode_decay']
    pad_factor = _SHARED['pad_factor']
    Npup       = len(_SHARED['ref_centroids'])
    min_y, max_y, min_x, max_x = _SHARED['crop_box']

    rng = np.random.default_rng(int(sample_seed))

    # 1. Aberración aleatoria con espectro de Kolmogorov
    scale_factor = rng.uniform(turb_min, turb_max)
    z_amps       = rng.normal(0.0, scale_factor * mode_decay)   # amplitudes en waves
    z_amps[0]    = 0.0                                          # piston = 0

    # 2. Sumar modos vectorizadamente
    phase_ab = np.tensordot(z_amps.astype(np.float32), Zgrid, axes=([0], [0]))  # (Nsq, Nsq)
    phase_ab *= 2.0 * np.pi

    # 3. Propagar al plano de Fourier (complex64 local)
    phase_total = np.mod(phase_base + phase_ab, 2.0 * np.pi)
    Uin = mask_total * np.exp(1j * phase_total.astype(np.float32))
    If, Nx_pad, Ny_pad = _propagate(Uin, pad_factor)
    del Uin, phase_total, phase_ab

    # 4. Ruido CMOS en noise_ratio% de las muestras, con parámetros variados
    if rng.random() < noise_ratio:
        If = apply_detector_noise(
            If,
            Phi=rng.uniform(6e6, 1e7),
            t_exp=rng.uniform(1.8, 2.8),
            eta=0.7, sigma_read=25.0, N_FWC=30000.0
        )

    # 5. Recortar ROI global, clampear negativos, normalizar
    I_roi = np.maximum(If[min_y:max_y, min_x:max_x], 0.0).astype(np.float32)
    del If
    max_v = float(np.max(I_roi))
    if max_v > 0:
        I_roi /= max_v

    # 6. Resize a out_resolution × out_resolution
    zoom_y = out_resolution / I_roi.shape[0]
    zoom_x = out_resolution / I_roi.shape[1]
    I_resized = ndi.zoom(I_roi, (zoom_y, zoom_x), order=1).astype(np.float32)
    del I_roi
    max_r = float(np.max(I_resized))
    if max_r > 0:
        I_resized /= max_r

    # 7. Ground Truth analítico: offsets en píxeles del espacio global
    z_amps_rad     = z_amps * 2.0 * np.pi
    s_true         = A_cart @ z_amps_rad
    delta_col_true = s_true[:Npup] * Nx_pad / (2.0 * np.pi)
    delta_row_true = s_true[Npup:] * Ny_pad / (2.0 * np.pi)
    delta_true     = np.column_stack([delta_row_true, delta_col_true]).astype(np.float32)

    return I_resized, delta_true


# ──────────────────────────────────────────────────────────────────────────────
# Función principal
# ──────────────────────────────────────────────────────────────────────────────
def generate_dataset_patch(
    n_samples=3000,
    out_resolution=512,
    noise_ratio=0.5,
    turb_min=0.1,
    turb_max=5.0,
    n_workers=None,
    save_prefix='dataset_patch_3k'
):
    print("=" * 75)
    print("   GENERADOR DE DATASET GLOBAL PARA PATCHNET (OVWS, l=1)")
    print("=" * 75)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        print(f"Error: No se encontró {ref_file}. Ejecuta primero generate_reference.py")
        sys.exit(1)

    # Leer metadatos para el log
    data = np.load(ref_file)
    ref_centroids = data['ref_centroids']
    Npup   = len(ref_centroids)
    margin = 220
    min_y  = max(0, int(np.min(ref_centroids[:, 0]) - margin))
    max_y  = int(np.max(ref_centroids[:, 0]) + margin)
    min_x  = max(0, int(np.min(ref_centroids[:, 1]) - margin))
    max_x  = int(np.max(ref_centroids[:, 1]) + margin)

    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)

    # Cada worker se reinicia cada TASKS_PER_CHILD tareas para liberar
    # memoria fragmentada y evitar el fallo de allocación contigua en Windows.
    TASKS_PER_CHILD = 300
    # Tamaño de lote intermedio: guardar en disco cada CHUNK_SIZE muestras
    # para no perder progreso si hay un crash tardío.
    CHUNK_SIZE = 500

    print(f"Subaperturas     : {Npup}")
    print(f"Muestras         : {n_samples}")
    print(f"Resolución       : {out_resolution}×{out_resolution} px")
    print(f"Zona activa      : [{min_y}:{max_y}, {min_x}:{max_x}] ({max_y-min_y}×{max_x-min_x} px)")
    print(f"Turbulencia (K)  : scale_factor ∈ [{turb_min}, {turb_max}]")
    print(f"Ruido CMOS       : {int(noise_ratio*100)}% de las muestras")
    print(f"Workers CPU      : {n_workers}  (reinicio cada {TASKS_PER_CHILD} tareas)")
    print(f"Guardado parcial : cada {CHUNK_SIZE} muestras")
    print()

    seeds = np.random.SeedSequence(42).generate_state(n_samples)
    args_list = [
        (int(seeds[i]), out_resolution, turb_min, turb_max, noise_ratio)
        for i in range(n_samples)
    ]

    inf_dir    = os.path.dirname(os.path.abspath(__file__))
    tmp_prefix = os.path.join(inf_dir, f'_tmp_{save_prefix}_chunk_')
    chunk_files = []

    t0 = time.time()
    chunk_start = 0

    while chunk_start < n_samples:
        chunk_end  = min(chunk_start + CHUNK_SIZE, n_samples)
        curr_n     = chunk_end - chunk_start
        chunk_imgs = np.zeros((curr_n, out_resolution, out_resolution), dtype=np.float32)
        chunk_tgts = np.zeros((curr_n, Npup, 2), dtype=np.float32)

        # Pool con maxtasksperchild: cada worker se reinicia tras TASKS_PER_CHILD tareas
        with mp.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(ref_file,),
            maxtasksperchild=TASKS_PER_CHILD
        ) as pool:
            sub_args = args_list[chunk_start:chunk_end]
            for local_i, (img, tgt) in enumerate(
                pool.imap(_process_sample, sub_args, chunksize=4)
            ):
                chunk_imgs[local_i] = img
                chunk_tgts[local_i] = tgt
                global_i = chunk_start + local_i
                if (global_i + 1) % 200 == 0 or (global_i + 1) == n_samples:
                    el  = time.time() - t0
                    eta = el / (global_i + 1) * (n_samples - global_i - 1)
                    print(f"  [{global_i+1:05d}/{n_samples}]  {el:6.1f}s  ETA: {eta:.1f}s")

        # Guardar lote en disco y liberar RAM
        chunk_path = f"{tmp_prefix}{len(chunk_files)}.npz"
        np.savez(chunk_path, images=chunk_imgs, targets=chunk_tgts)
        chunk_files.append(chunk_path)
        del chunk_imgs, chunk_tgts
        print(f"  → Lote {len(chunk_files)} guardado ({chunk_start}–{chunk_end-1})")
        chunk_start = chunk_end

    # ── Consolidación con memmap: escribe a disco sin cargar todo en RAM ──────
    print("\n  Consolidando lotes...")

    n_train = int(0.80 * n_samples)
    n_val   = int(0.10 * n_samples)
    n_test  = n_samples - n_train - n_val
    perm    = np.random.default_rng(0).permutation(n_samples)

    # dest[i] = partición del i-ésimo muestra global (0=train, 1=val, 2=test)
    dest = np.empty(n_samples, dtype=np.int8)
    dest[perm[:n_train]]                  = 0
    dest[perm[n_train:n_train + n_val]]   = 1
    dest[perm[n_train + n_val:]]          = 2

    H = W = out_resolution
    names    = ['train', 'val', 'test']
    sizes    = [n_train, n_val, n_test]
    shapes_i = [(s, H, W)       for s in sizes]
    shapes_t = [(s, Npup, 2)    for s in sizes]

    mm_img_paths = [os.path.join(inf_dir, f'_mm_{save_prefix}_{n}_img.dat') for n in names]
    mm_tgt_paths = [os.path.join(inf_dir, f'_mm_{save_prefix}_{n}_tgt.dat') for n in names]

    mm_imgs = [np.memmap(p, dtype='float32', mode='w+', shape=s) for p, s in zip(mm_img_paths, shapes_i)]
    mm_tgts = [np.memmap(p, dtype='float32', mode='w+', shape=s) for p, s in zip(mm_tgt_paths, shapes_t)]
    ptrs    = [0, 0, 0]

    global_offset = 0
    for cf in chunk_files:
        with np.load(cf) as d:
            ci = d['images'].copy()   # .copy() libera el handle del archivo en Windows
            ct = d['targets'].copy()
        for local_j in range(len(ci)):
            p          = int(dest[global_offset + local_j])
            pos        = ptrs[p]
            mm_imgs[p][pos] = ci[local_j]
            mm_tgts[p][pos] = ct[local_j]
            ptrs[p]   += 1
        global_offset += len(ci)
        os.remove(cf)
        print(f"    lote procesado → train:{ptrs[0]}  val:{ptrs[1]}  test:{ptrs[2]}")

    for mm in mm_imgs + mm_tgts:
        mm.flush()
        del mm

    # Guardar .npz final leyendo desde memmaps (nunca en RAM completo)
    print("  Comprimiendo y guardando .npz final...")
    out_path = os.path.join(inf_dir, f'{save_prefix}.npz')
    np.savez_compressed(
        out_path,
        train_images  = np.memmap(mm_img_paths[0], dtype='float32', mode='r', shape=shapes_i[0]),
        train_targets = np.memmap(mm_tgt_paths[0], dtype='float32', mode='r', shape=shapes_t[0]),
        val_images    = np.memmap(mm_img_paths[1], dtype='float32', mode='r', shape=shapes_i[1]),
        val_targets   = np.memmap(mm_tgt_paths[1], dtype='float32', mode='r', shape=shapes_t[1]),
        test_images   = np.memmap(mm_img_paths[2], dtype='float32', mode='r', shape=shapes_i[2]),
        test_targets  = np.memmap(mm_tgt_paths[2], dtype='float32', mode='r', shape=shapes_t[2]),
        crop_box      = np.array([min_y, max_y, min_x, max_x]),
        out_resolution= np.array(out_resolution),
    )

    for p in mm_img_paths + mm_tgt_paths:
        if os.path.exists(p):
            os.remove(p)

    total_time = (time.time() - t0) / 60.0
    size_mb    = os.path.getsize(out_path) / 1024**2
    print()
    print("=" * 75)
    print(f"Dataset guardado : {out_path}")
    print(f"Tamaño           : {size_mb:.1f} MB  |  Tiempo total: {total_time:.2f} min")
    print(f"Train: {n_train}  |  Val: {n_val}  |  Test: {n_test}")
    print(f"crop_box         : [{min_y}, {max_y}, {min_x}, {max_x}]")
    print("=" * 75)


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Generar dataset global para PatchNet")
    parser.add_argument('--samples',  type=int,   default=3000,               help="Número de muestras (default: 3000)")
    parser.add_argument('--res',      type=int,   default=512,                help="Resolución de entrada (default: 512)")
    parser.add_argument('--turb_min', type=float, default=0.1,                help="Fuerza mínima Kolmogorov (default: 0.1)")
    parser.add_argument('--turb_max', type=float, default=5.0,                help="Fuerza máxima Kolmogorov (default: 5.0)")
    parser.add_argument('--noise',    type=float, default=0.5,                help="Fracción con ruido CMOS (default: 0.5)")
    parser.add_argument('--workers',  type=int,   default=None,               help="Workers CPU (default: N_cores - 1)")
    parser.add_argument('--prefix',   type=str,   default='dataset_patch_3k', help="Prefijo del archivo de salida")
    args = parser.parse_args()

    generate_dataset_patch(
        n_samples=args.samples,
        out_resolution=args.res,
        noise_ratio=args.noise,
        turb_min=args.turb_min,
        turb_max=args.turb_max,
        n_workers=args.workers,
        save_prefix=args.prefix,
    )
