"""
inferencia/generate_dataset_fast.py

Generación de Dataset Sintético a Resolución Nativa 1:1 – Versión Paralela (CPU Multi-core).

Usa multiprocessing.Pool para distribuir la generación de muestras entre todos los
núcleos disponibles de la CPU, logrando una aceleración aproximada de N_cores veces
respecto al script secuencial.

Uso:
    python inferencia/generate_dataset_fast.py
    python inferencia/generate_dataset_fast.py --patch_size 64 --num_samples 5000
    python inferencia/generate_dataset_fast.py --workers 8
"""

import os
import sys
import time
import numpy as np
import multiprocessing as mp

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.zernike_noll import zernike_noll_single_mode, zernike_noll_radial_orders, zernike_noll_derivatives_cartesian
from functions.apply_detector_noise import apply_detector_noise

# Variables globales compartidas entre workers (inicializadas una vez por worker)
_SHARED = {}


def _init_worker(ref_path):
    """Carga datos de referencia y pre-computa bases de Zernike y matriz analítica una sola vez por worker."""
    data = np.load(ref_path)
    cx_list     = data['cx_list']
    cy_list     = data['cy_list']
    ref_centroids = data['ref_centroids']
    idx_central = int(data['idx_central'])
    Nsq = int(data['Nsq'])
    px = float(data['px']); py = float(data['py'])
    nx = float(data['nx']); ny = float(data['ny']); s = float(data['s'])
    l  = int(data['l']) if 'l' in data else 0
    R  = int(data['R'])
    total_w    = float(data['total_w'])
    pad_factor = float(data['pad_factor'])
    win        = int(data['win'])

    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    phase_base, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    Rnorm = total_w / 2.0
    rho   = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Matriz analítica cartesiana exacta para Ground Truth
    A_cart = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)

    # Factor de decaimiento modal según la varianza formal de Noll (Kolmogorov): (n + 1)^(-11/6)
    radial_order_n = zernike_noll_radial_orders(num_modes=10)
    mode_decay = np.zeros(10, dtype=np.float32)
    mode_decay[1:] = (radial_order_n[1:] + 1.0) ** (-11.0 / 6.0)

    zernike_bases = []
    for mode_idx in range(1, 11):
        zb = zernike_noll_single_mode(rho, theta, mode_idx).astype(np.float32)
        zb[rho > 1] = 0.0
        zernike_bases.append(zb)
    zernike_bases = np.array(zernike_bases, dtype=np.float32)  # (10, H, W)

    Ny_pad = int(Nsq * pad_factor)
    Nx_pad = int(Nsq * pad_factor)

    _SHARED['phase_base']    = phase_base
    _SHARED['mask_total']    = mask_total
    _SHARED['ax_list']       = ax_list
    _SHARED['ay_list']       = ay_list
    _SHARED['ref_centroids'] = ref_centroids
    _SHARED['A_cart']        = A_cart
    _SHARED['zernike_bases'] = zernike_bases
    _SHARED['mode_decay']    = mode_decay
    _SHARED['Ny_pad']        = Ny_pad
    _SHARED['Nx_pad']        = Nx_pad
    _SHARED['win']           = win
    _SHARED['pad_factor']    = pad_factor


def _process_sample(args):
    """Genera una sola muestra: 1 frente de onda aberrado -> Npup parches con etiquetas Ground Truth analíticas."""
    sample_seed, patch_size, turb_min, turb_max, add_noise = args

    phase_base    = _SHARED['phase_base']
    mask_total    = _SHARED['mask_total']
    ax_list       = _SHARED['ax_list']
    ay_list       = _SHARED['ay_list']
    ref_centroids = _SHARED['ref_centroids']
    A_cart        = _SHARED['A_cart']
    zernike_bases = _SHARED['zernike_bases']
    mode_decay    = _SHARED['mode_decay']
    Ny_pad        = _SHARED['Ny_pad']
    Nx_pad        = _SHARED['Nx_pad']
    pad_factor    = _SHARED['pad_factor']

    rng = np.random.default_rng(int(sample_seed))
    scale_factor = rng.uniform(turb_min, turb_max)
    mode_std = scale_factor * mode_decay
    z_amps = rng.normal(loc=0.0, scale=mode_std)
    z_amps[0] = 0.0  # Piston = 0

    # Suma vectorizada (sin loop Python por modo)
    Zab = np.tensordot(z_amps.astype(np.float32), zernike_bases, axes=([0], [0]))

    phi_ab        = 2.0 * np.pi * Zab
    phase_total   = phase_base.copy()
    phase_total[mask_total] += phi_ab[mask_total]
    phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
    Uin           = mask_total * np.exp(1j * phase_wrapped)

    If_clean, _, _ = propagate_fourier_plane(Uin, pad_factor)

    # Inyección opcional de ruido usando directamente apply_detector_noise
    if add_noise:
        phi_flux = rng.uniform(5e6, 2e8)
        t_exp = rng.uniform(0.5, 3.0)
        If_proc = apply_detector_noise(If_clean, Phi=phi_flux, t_exp=t_exp, eta=0.7, sigma_read=30.0, N_FWC=30000.0)
    else:
        If_proc = If_clean

    # Cálculo analítico exacto de Centroides Ground Truth a partir de Zernike (en rad)
    Npup = len(ax_list)
    s_true = A_cart @ (z_amps.astype(np.float64) * 2.0 * np.pi)
    delta_col_true = s_true[:Npup] * Nx_pad / (2.0 * np.pi)
    delta_row_true = s_true[Npup:] * Ny_pad / (2.0 * np.pi)
    c_gt = ref_centroids + np.column_stack([delta_row_true, delta_col_true])

    half_patch = patch_size // 2

    patches = np.zeros((Npup, patch_size, patch_size), dtype=np.float32)
    targets = np.zeros((Npup, 2), dtype=np.float32)

    for i in range(Npup):
        cx_exp = int(np.round(ax_list[i] * Nx_pad) + Nx_pad // 2)
        cy_exp = int(np.round(ay_list[i] * Ny_pad) + Ny_pad // 2)

        r0 = cy_exp - half_patch
        r1 = cy_exp + half_patch
        c0 = cx_exp - half_patch
        c1 = cx_exp + half_patch

        patch = If_proc[r0:r1, c0:c1].astype(np.float32)
        p_max = float(np.max(patch))
        if p_max > 0:
            patch = patch / p_max

        patches[i] = patch
        targets[i] = [c_gt[i, 0] - r0, c_gt[i, 1] - c0]

    return patches, targets


def generate_patch_dataset_fast(num_samples=5000, patch_size=128,
                                output_file='dataset_patches.npz', n_workers=None,
                                turb_min=0.1, turb_max=4.0, add_noise=False):
    ref_file = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ref_data.npz'))
    if not os.path.exists(ref_file):
        print(f"Error: No se encontro {ref_file}.")
        sys.exit(1)

    cpu_count = mp.cpu_count()
    if n_workers is None:
        n_workers = min(8, cpu_count)

    # Inicializar en proceso principal para obtener Npup
    _init_worker(ref_file)
    Npup          = len(_SHARED['ax_list'])
    total_patches = num_samples * Npup

    print(f"\n{'='*60}")
    print(f"   GENERACION DE DATASET (PARALELA) - {n_workers}/{cpu_count} cores")
    print(f"{'='*60}")
    print(f"  Muestras totales:       {num_samples}")
    print(f"  Tamano de parche:       {patch_size}x{patch_size}")
    print(f"  Subaperturas:           {Npup}")
    print(f"  Total de parches:       {total_patches}")
    print(f"  Rango de turbulencia:   [{turb_min:.2f} a {turb_max:.2f}]")
    print(f"  Ruido de detector:      {'ACTIVADO (Poisson + Readout 30e-)' if add_noise else 'DESACTIVADO (Limpio)'}")
    print(f"  Workers CPU:            {n_workers}")
    print(f"{'='*60}\n")

    seeds     = np.arange(num_samples, dtype=np.int64)
    args_list = [(int(s), patch_size, float(turb_min), float(turb_max), bool(add_noise)) for s in seeds]

    # Procesamiento por lotes en RAM (máximo 2500 muestras por lote ~ 2.9 GB de RAM)
    batch_samples = min(2500, num_samples)
    out_dir = os.path.dirname(os.path.abspath(output_file)) if os.path.isabs(output_file) else os.path.join(os.path.dirname(__file__), os.path.dirname(output_file))
    os.makedirs(out_dir, exist_ok=True)
    temp_prefix = os.path.join(out_dir, "_temp_chunk_")

    chunk_files = []
    t_start = time.time()

    with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(ref_file,)) as pool:
        for chunk_start in range(0, num_samples, batch_samples):
            chunk_end = min(chunk_start + batch_samples, num_samples)
            curr_samples = chunk_end - chunk_start
            curr_patches_count = curr_samples * Npup

            chunk_patches = np.zeros((curr_patches_count, patch_size, patch_size), dtype=np.float32)
            chunk_targets = np.zeros((curr_patches_count, 2), dtype=np.float32)

            sub_args = args_list[chunk_start:chunk_end]
            for local_i, (patches_i, targets_i) in enumerate(pool.imap(_process_sample, sub_args, chunksize=8)):
                sp = local_i * Npup
                ep = sp + Npup
                chunk_patches[sp:ep] = patches_i
                chunk_targets[sp:ep] = targets_i

                global_i = chunk_start + local_i
                if (global_i + 1) % 500 == 0 or (global_i + 1) == num_samples:
                    elapsed = time.time() - t_start
                    rate    = (global_i + 1) / elapsed
                    eta     = (num_samples - global_i - 1) / rate if rate > 0 else 0
                    print(f"  [{global_i+1:>5}/{num_samples}]  {elapsed:>6.1f}s  "
                          f"rate={rate:.1f} muestras/s  ETA={eta:.0f}s")

            # Guardar lote temporal en disco y liberar RAM
            chunk_file = f"{temp_prefix}{len(chunk_files)}.npz"
            np.savez(chunk_file, patches=chunk_patches, targets=chunk_targets)
            chunk_files.append(chunk_file)
            del chunk_patches, chunk_targets

    print("\n  Consolidando lotes en archivo final...")
    # División global 80/10/10 en número de muestras
    samples_train = int(0.80 * num_samples)
    samples_val   = int(0.10 * num_samples)
    samples_test  = num_samples - samples_train - samples_val

    n_train = samples_train * Npup
    n_val   = samples_val * Npup
    n_test  = samples_test * Npup

    # Crear arrays consolidados por partición
    train_patches = np.zeros((n_train, patch_size, patch_size), dtype=np.float32)
    train_targets = np.zeros((n_train, 2), dtype=np.float32)
    val_patches   = np.zeros((n_val, patch_size, patch_size), dtype=np.float32)
    val_targets   = np.zeros((n_val, 2), dtype=np.float32)
    test_patches  = np.zeros((n_test, patch_size, patch_size), dtype=np.float32)
    test_targets  = np.zeros((n_test, 2), dtype=np.float32)

    train_ptr = 0
    val_ptr   = 0
    test_ptr  = 0
    sample_ptr = 0

    for cfile in chunk_files:
        cdata = np.load(cfile)
        cp = cdata['patches']
        ct = cdata['targets']
        n_p = len(cp)
        n_s = n_p // Npup

        for s_idx in range(n_s):
            sp = s_idx * Npup
            ep = sp + Npup
            curr_s_idx = sample_ptr + s_idx

            if curr_s_idx < samples_train:
                train_patches[train_ptr:train_ptr + Npup] = cp[sp:ep]
                train_targets[train_ptr:train_ptr + Npup] = ct[sp:ep]
                train_ptr += Npup
            elif curr_s_idx < samples_train + samples_val:
                val_patches[val_ptr:val_ptr + Npup] = cp[sp:ep]
                val_targets[val_ptr:val_ptr + Npup] = ct[sp:ep]
                val_ptr += Npup
            else:
                test_patches[test_ptr:test_ptr + Npup] = cp[sp:ep]
                test_targets[test_ptr:test_ptr + Npup] = ct[sp:ep]
                test_ptr += Npup

        sample_ptr += n_s
        cdata.close()
        os.remove(cfile)

    out_path = os.path.abspath(output_file) if os.path.isabs(output_file) else os.path.join(os.path.dirname(__file__), output_file)
    np.savez_compressed(
        out_path,
        train_patches=train_patches,
        train_targets=train_targets,
        val_patches=val_patches,
        val_targets=val_targets,
        test_patches=test_patches,
        test_targets=test_targets,
        patch_size=patch_size,
        Npup=Npup
    )

    del train_patches, train_targets, val_patches, val_targets, test_patches, test_targets

    elapsed_total = time.time() - t_start
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"\n{'='*60}")
    print(f"  Dataset guardado: '{out_path}'")
    print(f"  Tamano: {size_mb:.2f} MB  |  Tiempo total: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"  Parches Entrenamiento: {n_train}")
    print(f"  Parches Validacion:    {n_val}")
    print(f"  Parches Prueba:        {n_test}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Generacion paralela de dataset de parches 1:1")
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--patch_size',  type=int, default=128)
    parser.add_argument('--turb_min',    type=float, default=0.1, help="Escala minima de turbulencia (default: 0.1)")
    parser.add_argument('--turb_max',    type=float, default=4.0, help="Escala maxima de turbulencia (default: 4)")
    parser.add_argument('--add_noise',   action='store_true', help="Inyecta ruido de Poisson y de lectura realista")
    parser.add_argument('--workers',     type=int, default=None,
                        help="Numero de workers CPU (default: N_cores - 1)")
    parser.add_argument('--output_file', type=str, default=None)
    args = parser.parse_args()

    default_suffix = '_noisy' if args.add_noise else ''
    out_name = (args.output_file if args.output_file
                else f'dataset_patches_{args.patch_size}{default_suffix}.npz' if args.patch_size != 128
                else f'dataset_patches{default_suffix}.npz')

    generate_patch_dataset_fast(
        num_samples=args.num_samples,
        patch_size=args.patch_size,
        output_file=out_name,
        n_workers=args.workers,
        turb_min=args.turb_min,
        turb_max=args.turb_max,
        add_noise=args.add_noise
    )
