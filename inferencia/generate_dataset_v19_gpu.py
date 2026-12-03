"""
inferencia/generate_dataset_v19_gpu.py

Generador de Dataset v19 para SpotNet acelerado por GPU (NVIDIA PyTorch CUDA).
Configuración Solicitada:
1. Centrado Dinámico con PatchNet Real (Cero Jitter):
   - Cada imagen generada se procesa directamente con PatchNet (patchnet_model_v1.pth en GPU).
   - Las ventanas de 128x128 px se centran exactamente en las predicciones devueltas por PatchNet.
   - Sin jitter artificial: SpotNet se entrena para ver el mundo exactamente como PatchNet se lo entrega.
2. Turbulencia Aumentada (turb_max = 6.0):
   - Categoría A (30% Modos Puros):
       * Z2, Z3: hasta 4.2 lambda
       * Z4, Z5, Z6: hasta 2.2 lambda
       * Z7 a Z10: hasta 1.4 lambda
   - Categoría B (20% Combinaciones): turbulencia en [0.1, 6.0]
   - Categoría C (40% Kolmogorov): turbulencia en [0.1, 6.0]
   - Categoría D (10% Calibración): turbulencia baja (< 0.05 lambda)
3. Ruido CMOS Realista Solicitado:
   - 70% Ruidoso / 30% Limpio (sigma_read in [25, 35] e-, Phi in [1e7, 1e9] fot/s).

Uso:
    python inferencia/generate_dataset_v19_gpu.py --num_samples 10000
"""

import os
import sys
import time
import argparse
import numpy as np
import gc
import torch

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_radial_orders,
    zernike_noll_derivatives_cartesian
)
from inferencia.model_patchnet import PatchNet, predict_patchnet_centers


def generate_dataset_v19_gpu(
    num_samples=10000,
    patch_size=128,
    output_file='inferencia/dataset_patches_128_v19.npz',
    turb_min=0.1,
    turb_max=6.0
):
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    patchnet_weights = os.path.join(base_dir, 'inferencia', 'patchnet_model_v1.pth')
    patchnet_meta    = os.path.join(base_dir, 'inferencia', 'dataset_patch_6k.npz')

    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"No se encontró {ref_file}")
    if not os.path.exists(patchnet_weights):
        raise FileNotFoundError(f"No se encontró {patchnet_weights}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*75}")
    print(f"   GENERADOR DATASET V19 (GPU CUDA + CENTRADO DIRECTO CON PATCHNET)")
    print(f"{'='*75}")
    print(f"  Dispositivo:             {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")
    print(f"  Muestras totales:        {num_samples:,} frentes ({num_samples * 19:,} parches)")
    print(f"  Tamaño de parche:        {patch_size}x{patch_size} px")
    print(f"  Fuerza de Turbulencia:   Rango ampliado [0.10, {turb_max:.2f}]")
    print(f"  Modal Dropout:           30% Puros | 20% Comb | 40% Kolmogorov | 10% Planos")
    print(f"  Ruido CMOS:              70% Ruidoso / 30% Limpio (sigma_read in [25, 35] e-)")
    print(f"  Ventanas de recorte:     PREDICCIONES REALES DE PATCHNET (Sin Jitter)")
    print(f"  Salida:                  {output_file}")
    print(f"{'='*75}\n")

    # 1. Cargar Metadatos y Bases Ópticas
    ref_data = np.load(ref_file)
    cx_list       = ref_data['cx_list']
    cy_list       = ref_data['cy_list']
    ref_centroids = ref_data['ref_centroids']
    idx_central   = int(ref_data['idx_central'])
    Nsq           = int(ref_data['Nsq'])
    px            = float(ref_data['px'])
    py            = float(ref_data['py'])
    nx            = float(ref_data['nx'])
    ny            = float(ref_data['ny'])
    s             = float(ref_data['s'])
    l             = int(ref_data['l']) if 'l' in ref_data else 1
    R             = int(ref_data['R'])
    total_w       = float(ref_data['total_w'])
    pad_factor    = float(ref_data['pad_factor'])

    meta_pn = np.load(patchnet_meta)
    crop_box = meta_pn['crop_box'] if 'crop_box' in meta_pn else None

    # Cargar PatchNet en GPU
    print("Cargando PatchNet en GPU...")
    pnet_model = PatchNet(in_resolution=512, num_subapertures=len(cx_list)).to(device)
    pnet_model.load_state_dict(torch.load(patchnet_weights, map_location=device, weights_only=True))
    pnet_model.eval()

    Npup = len(cx_list)
    Ny_pad = int(Nsq * pad_factor)
    Nx_pad = int(Nsq * pad_factor)

    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    phase_base, mask_total, _, _ = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    Rnorm = total_w / 2.0
    rho   = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    A_cart = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)

    radial_order_n = zernike_noll_radial_orders(num_modes=10)
    mode_decay = np.zeros(10, dtype=np.float32)
    mode_decay[1:] = (radial_order_n[1:] + 1.0) ** (-11.0 / 6.0)

    # Precomputar bases Zernike en GPU
    z_bases_np = []
    for m in range(1, 11):
        zb = zernike_noll_single_mode(rho, theta, m).astype(np.float32)
        zb[rho > 1] = 0.0
        z_bases_np.append(zb)
    z_bases = torch.tensor(np.array(z_bases_np), dtype=torch.float32, device=device)

    mask_gpu       = torch.tensor(mask_total, dtype=torch.bool, device=device)
    phase_base_gpu = torch.tensor(phase_base, dtype=torch.float32, device=device)

    pad_y0 = (Ny_pad - Nsq) // 2
    pad_y1 = Ny_pad - Nsq - pad_y0
    pad_x0 = (Nx_pad - Nsq) // 2
    pad_x1 = Nx_pad - Nsq - pad_x0

    # 2. Asignación de Memoria Mapeada en Disco SSD (Evita colapso de RAM)
    total_patches = num_samples * Npup
    temp_patches_file = os.path.join(base_dir, 'inferencia', 'temp_patches.dat')
    temp_targets_file = os.path.join(base_dir, 'inferencia', 'temp_targets.dat')

    all_patches = np.memmap(temp_patches_file, dtype=np.float32, mode='w+', shape=(total_patches, patch_size, patch_size))
    all_targets = np.memmap(temp_targets_file, dtype=np.float32, mode='w+', shape=(total_patches, 2))
    half_patch = patch_size // 2
    rng = np.random.default_rng(2026)

    t_start = time.time()
    print("Iniciando bucle de generación acelerado en GPU y guardado progresivo en SSD...")

    with torch.no_grad():
        for s_idx in range(num_samples):
            # Selección de perfil modal
            cat = rng.uniform(0.0, 1.0)
            z_amps = np.zeros(10, dtype=np.float32)

            if cat < 0.30:
                m_sel = rng.integers(1, 10)
                if m_sel in [1, 2]:
                    max_amp = rng.uniform(0.2, 4.2)
                elif m_sel in [3, 4, 5]:
                    max_amp = rng.uniform(0.2, 2.2)
                else:
                    max_amp = rng.uniform(0.2, 1.4)
                z_amps[m_sel] = rng.uniform(-max_amp, max_amp)

            elif cat < 0.50:
                num_active = rng.integers(2, 9)
                active_modes = rng.choice(np.arange(1, 10), size=num_active, replace=False)
                scale_factor = rng.uniform(turb_min, turb_max)
                for m in active_modes:
                    std = scale_factor * mode_decay[m]
                    z_amps[m] = rng.normal(0.0, std)

            elif cat < 0.90:
                scale_factor = rng.uniform(turb_min, turb_max)
                z_amps = rng.normal(0.0, scale_factor * mode_decay).astype(np.float32)
                z_amps[0] = 0.0

            else:
                scale_factor = rng.uniform(0.01, 0.12)
                z_amps = rng.normal(0.0, scale_factor * mode_decay).astype(np.float32)
                z_amps[0] = 0.0

            # Propagación Óptica CUDA FFT2
            z_amps_t = torch.tensor(z_amps, dtype=torch.float32, device=device)
            Zab = torch.tensordot(z_amps_t, z_bases, dims=([0], [0]))
            phi_ab = 2.0 * np.pi * Zab

            phase_tot = phase_base_gpu.clone()
            phase_tot[mask_gpu] += phi_ab[mask_gpu]
            phase_wrap = torch.remainder(phase_tot, 2.0 * np.pi)

            Uin_small = torch.zeros((Nsq, Nsq), dtype=torch.complex64, device=device)
            Uin_small[mask_gpu] = torch.exp(1j * phase_wrap[mask_gpu].to(torch.complex64))

            Uin_pad = torch.nn.functional.pad(Uin_small, (pad_x0, pad_x1, pad_y0, pad_y1))
            Uout = torch.fft.fftshift(torch.fft.fft2(torch.fft.fftshift(Uin_pad)))
            If_clean_gpu = torch.abs(Uout) ** 2
            del Uout, Uin_pad, Uin_small, phase_wrap, phase_tot, phi_ab, Zab, z_amps_t

            # Ruido CMOS ejecutado directamente en GPU
            is_noisy = (rng.uniform(0.0, 1.0) < 0.70)
            if is_noisy:
                phi_flux   = rng.uniform(1.0e7, 1.0e9)
                t_exp      = rng.uniform(0.01, 5.0)
                sigma_read = rng.uniform(25.0, 35.0)
                I_sum = If_clean_gpu.sum()
                I_norm = If_clean_gpu / I_sum if I_sum > 0 else If_clean_gpu
                n_bar = 0.7 * (phi_flux * t_exp) * I_norm
                n_shot = torch.clamp(n_bar + torch.sqrt(torch.clamp(n_bar, min=0.0)) * torch.randn_like(n_bar), min=0.0)
                n_raw = n_shot + sigma_read * torch.randn_like(n_bar)
                If_proc = torch.clamp(n_raw, max=30000.0).cpu().numpy().astype(np.float32)
                del I_norm, n_bar, n_shot, n_raw, If_clean_gpu
            else:
                If_proc = If_clean_gpu.cpu().numpy().astype(np.float32)
                del If_clean_gpu

            # Centroides Ground Truth Analíticos
            s_true = A_cart @ (z_amps.astype(np.float64) * 2.0 * np.pi)
            delta_col_true = s_true[:Npup] * Nx_pad / (2.0 * np.pi)
            delta_row_true = s_true[Npup:] * Ny_pad / (2.0 * np.pi)
            c_gt = ref_centroids + np.column_stack([delta_row_true, delta_col_true])

            # Centrado con PatchNet
            crop_centers = predict_patchnet_centers(
                model=pnet_model,
                If=If_proc,
                ref_centroids=ref_centroids,
                device=device,
                crop_box=crop_box
            )

            offset = s_idx * Npup
            for i in range(Npup):
                cy_c = int(np.round(crop_centers[i, 0]))
                cx_c = int(np.round(crop_centers[i, 1]))

                r0 = cy_c - half_patch
                r1 = cy_c + half_patch
                c0 = cx_c - half_patch
                c1 = cx_c + half_patch

                if r0 < 0 or r1 > Ny_pad or c0 < 0 or c1 > Nx_pad:
                    pad_top   = max(0, -r0)
                    pad_bot   = max(0, r1 - Ny_pad)
                    pad_left  = max(0, -c0)
                    pad_right = max(0, c1 - Nx_pad)
                    patch_raw = If_proc[max(0, r0):min(Ny_pad, r1), max(0, c0):min(Nx_pad, c1)]
                    patch = np.pad(patch_raw, ((pad_top, pad_bot), (pad_left, pad_right)), mode='constant')
                else:
                    patch = If_proc[r0:r1, c0:c1].astype(np.float32)

                p_max = float(np.max(patch))
                if p_max > 0:
                    patch = patch / p_max

                all_patches[offset + i] = patch
                all_targets[offset + i] = [c_gt[i, 0] - r0, c_gt[i, 1] - c0]

            del If_proc

            # Limpieza periódica de memoria RAM y VRAM
            if (s_idx + 1) % 500 == 0 or (s_idx + 1) == num_samples:
                all_patches.flush()
                all_targets.flush()
                gc.collect()
                if device == 'cuda':
                    torch.cuda.empty_cache()

                elapsed = time.time() - t_start
                rate = (s_idx + 1) / elapsed
                rem_s = (num_samples - (s_idx + 1)) / rate
                print(f"  Progreso: {s_idx + 1:,} / {num_samples:,} muestras ({(s_idx + 1)*Npup:,} parches) | "
                      f"Velocidad: {rate:.1f} m/s ({1000/rate:.1f} ms/m) | ETA: {rem_s/60:.1f} min")

    total_time = time.time() - t_start
    print(f"\nGeneración de parches completada en {total_time:.1f} s ({total_time / 60:.2f} min).")

    # 3. Partición y Guardado Final Comprimido
    print("Particionando Dataset (80% Train, 10% Val, 10% Test)...")
    n_train = int(total_patches * 0.80)
    n_val   = int(total_patches * 0.10)

    out_path = os.path.join(base_dir, output_file)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"Guardando directamente en '{out_path}'...")

    np.savez(
        out_path,
        train_patches=all_patches[:n_train],
        train_targets=all_targets[:n_train],
        val_patches=all_patches[n_train:n_train + n_val],
        val_targets=all_targets[n_train:n_train + n_val],
        test_patches=all_patches[n_train + n_val:],
        test_targets=all_targets[n_train + n_val:],
        patch_size=patch_size,
        Npup=Npup
    )

    # Eliminar archivos temporales de disco
    del all_patches, all_targets
    gc.collect()
    if os.path.exists(temp_patches_file):
        os.remove(temp_patches_file)
    if os.path.exists(temp_targets_file):
        os.remove(temp_targets_file)

    size_gb = os.path.getsize(out_path) / (1024**3)
    print(f"¡Dataset v19 guardado con éxito! ({size_gb:.2f} GB)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generador de Dataset v19 GPU para SpotNet")
    parser.add_argument('--num_samples', type=int, default=10000, help="Número de frentes de onda")
    parser.add_argument('--patch_size', type=int, default=128, help="Tamaño de parche")
    parser.add_argument('--turb_max', type=float, default=6.0, help="Fuerza máxima de turbulencia")
    parser.add_argument('--output', type=str, default='inferencia/dataset_patches_128_v19.npz', help="Ruta archivo de salida")
    args = parser.parse_args()

    generate_dataset_v19_gpu(
        num_samples=args.num_samples,
        patch_size=args.patch_size,
        turb_max=args.turb_max,
        output_file=args.output
    )