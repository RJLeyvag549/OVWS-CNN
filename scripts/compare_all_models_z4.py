"""
scripts/compare_all_models_z4.py

Script para evaluar TODOS los modelos SpotNet activos (v15 a v32) + CoG de una sola pasada
bajo una aberración fija (por defecto Z4 = 2.0 lambda), permitiendo configurar el ruido CMOS
con banderas de línea de comando o variables editables en la cabecera.

Uso:
    # 1. Sin ruido (Analítico limpio puro):
    python scripts/compare_all_models_z4.py --no_noise

    # 2. Con ruido predeterminado (t_exp = 1.0 s, Phi = 5e8, sigma_read = 30 e-):
    python scripts/compare_all_models_z4.py

    # 3. Manipulando los parámetros de ruido:
    python scripts/compare_all_models_z4.py --t_exp 0.05 --phi 1e8 --sigma_read 40

    # 4. Cambiando la amplitud de Z4 o el pre-tracking:
    python scripts/compare_all_models_z4.py --amp 2.5 --pretrack patchnet
"""

import os
import sys
import argparse
import numpy as np
import torch

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.locate_spotnet_centroids import locate_spotnet_centroids
from functions.apply_detector_noise import apply_detector_noise
from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_basis,
    zernike_noll_derivatives
)
from functions.rms_phase_error import rms_phase_error
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from inferencia.model_spotnet_5C import SpotNet5C


def find_model_path(model_name):
    p = os.path.join(base_dir, 'inferencia', model_name)
    return p if os.path.exists(p) else None


def main():
    parser = argparse.ArgumentParser(description="Comparador de TODOS los modelos SpotNet en Z4 con control de ruido.")
    parser.add_argument('--amp', type=float, default=2.0, help="Amplitud de Z4 en lambda (default 2.0)")
    parser.add_argument('--no_noise', action='store_true', help="Desactiva el ruido CMOS (campo analítico limpio puro)")
    parser.add_argument('--t_exp', type=float, default=1.0, help="Tiempo de exposición en segundos (default 1.0)")
    parser.add_argument('--phi', type=float, default=5.0e8, help="Flujo fotónico fot/s (default 5.0e8)")
    parser.add_argument('--sigma_read', type=float, default=30.0, help="Ruido de lectura e- (default 30.0)")
    parser.add_argument('--fwc', type=float, default=30000.0, help="Full Well Capacity / Saturación e- (default 30000)")
    parser.add_argument('--pretrack', type=str, default='patchnet', choices=['patchnet', 'none'], help="Método de pre-tracking")
    args = parser.parse_args()

    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"No se encontró {ref_file}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDispositivo activo: {device}")

    # 1. Cargar modelos activos en inferencia/
    loaded_models = {}
    print("\nCargando modelos SpotNet en memoria GPU...")
    for v in range(14, 35):
        m_name = f"spotnet_model_v{v}.pth"
        m_path = find_model_path(m_name)
        if m_path:
            try:
                m_obj = SpotNet5C(patch_size=128).to(device)
                m_obj.load_state_dict(torch.load(m_path, map_location=device))
                m_obj.eval()
                loaded_models[f"v{v}"] = m_obj
                print(f"  [OK] SpotNet v{v:<2} cargado desde: {os.path.basename(m_path)}")
            except Exception as e:
                print(f"  [ERR] No se pudo cargar {m_name}: {e}")

    if not loaded_models:
        print("Error: No se encontró ningún modelo en inferencia/.")
        return

    # 2. Cargar datos ópticos de referencia
    data = np.load(ref_file)
    ref_centroids = data['ref_centroids']
    cx_list       = data['cx_list']
    cy_list       = data['cy_list']
    idx_central   = int(data['idx_central'])
    Nsq           = int(data['Nsq'])
    px = float(data['px']); py = float(data['py'])
    nx = float(data['nx']); ny = float(data['ny']); s = float(data['s'])
    l  = int(data['l']) if 'l' in data else 1
    R  = int(data['R'])
    total_w       = float(data['total_w'])
    pad_factor    = float(data['pad_factor'])
    win           = int(data['win'])
    Rnorm         = total_w / 2.0

    # Rejilla física pupila
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # 3. Inyectar aberración Z4
    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )
    Zab = args.amp * zernike_noll_single_mode(rho, theta, 4)
    Zab[rho > 1] = 0.0
    phi_ab = 2.0 * np.pi * Zab
    phase_total[mask_total] += phi_ab[mask_total]
    phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
    Uin = mask_total * np.exp(1j * phase_wrapped)

    # 4. Propagar a Fraunhofer
    If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    apply_noise = not args.no_noise
    if apply_noise:
        If = apply_detector_noise(
            If_clean,
            Phi=args.phi,
            t_exp=args.t_exp,
            eta=0.7,
            sigma_read=args.sigma_read,
            N_FWC=args.fwc
        )
    else:
        If = If_clean.copy()

    # 5. Pre-tracking
    if args.pretrack == 'patchnet':
        dynamic_centers, _ = pretrack_vortex_patchnet(If, ref_centroids)
        pretrack_info = "PatchNet (CNN Global)"
    else:
        dynamic_centers = ref_centroids.copy()
        pretrack_info = "Ninguno (Estático puro en ref_centroids)"

    # Matrices de reconstrucción y evaluación RMS
    xr = np.linspace(-Rnorm, Rnorm, 200)
    yr = np.linspace(-Rnorm, Rnorm, 200)
    xr_grid, yr_grid = np.meshgrid(xr, yr)
    rhor = np.sqrt(xr_grid**2 + yr_grid**2) / Rnorm
    thetar = np.arctan2(yr_grid, xr_grid)
    mask_pupil_eval = rhor <= 1.0
    Zgrid = zernike_noll_basis(rhor, thetar)
    A_recon = zernike_noll_derivatives(cx_list, cy_list, Rnorm)

    phi_in = args.amp * Zgrid[..., 3] * (2.0 * np.pi)  # Modo 4 en índice 3
    phi_in[~mask_pupil_eval] = np.nan

    # 6. Reconstrucción CoG
    meas_cog = locate_weighted_centroids(
        If,
        ax_list=ax_list,
        ay_list=ay_list,
        Nx_pad=Nx_pad,
        Ny_pad=Ny_pad,
        win=win,
        override_centers=dynamic_centers
    )
    delta_cog = meas_cog - ref_centroids
    dWdx_cog = 2.0 * np.pi * delta_cog[:, 1] / Nx_pad
    dWdy_cog = 2.0 * np.pi * delta_cog[:, 0] / Ny_pad
    s_cog = np.concatenate([dWdx_cog, dWdy_cog])
    z_cog_rad, _, _, _ = np.linalg.lstsq(A_recon, s_cog, rcond=None)
    Wrec_cog = np.sum(Zgrid * z_cog_rad.reshape(1, 1, 10), axis=2)
    Wrec_cog[~mask_pupil_eval] = np.nan
    rmse_cog, _, _ = rms_phase_error(phi_in, Wrec_cog, mask=mask_pupil_eval, remove_piston=True)
    rmse_cog = float(rmse_cog)

    # 7. Reconstrucción con cada modelo SpotNet
    results = {}
    for m_tag, m_net in loaded_models.items():
        meas_snet = locate_spotnet_centroids(
            If,
            ax_list=ax_list,
            ay_list=ay_list,
            Nx_pad=Nx_pad,
            Ny_pad=Ny_pad,
            patch_size=128,
            model=m_net,
            device=device,
            override_centers=dynamic_centers
        )
        delta_snet = meas_snet - ref_centroids
        dWdx_snet = 2.0 * np.pi * delta_snet[:, 1] / Nx_pad
        dWdy_snet = 2.0 * np.pi * delta_snet[:, 0] / Ny_pad
        s_snet = np.concatenate([dWdx_snet, dWdy_snet])
        z_snet_rad, _, _, _ = np.linalg.lstsq(A_recon, s_snet, rcond=None)
        Wrec_snet = np.sum(Zgrid * z_snet_rad.reshape(1, 1, 10), axis=2)
        Wrec_snet[~mask_pupil_eval] = np.nan
        rmse_snet, _, _ = rms_phase_error(phi_in, Wrec_snet, mask=mask_pupil_eval, remove_piston=True)
        results[m_tag] = float(rmse_snet)

    # 8. Imprimir Tabla Comparativa Ordenada
    print(f"\n{'='*85}")
    print(f"   EVALUACIÓN COMPARATIVA EN UNA PASADA: CoG vs TODOS LOS MODELOS SPOTNET")
    print(f"{'='*85}")
    print(f"  Aberración evaluada:    Z4 (Defocus) = {args.amp:.2f} lambda ({args.amp * 2 * np.pi:.4f} rad)")
    print(f"  Pre-tracking:           {pretrack_info}")
    if apply_noise:
        print(f"  Ruido CMOS:             ACTIVADO (t_exp = {args.t_exp:.3f} s, Phi = {args.phi:.1e} fot/s, sigma_read = {args.sigma_read:.1f} e-)")
    else:
        print(f"  Ruido CMOS:             DESACTIVADO (Campo Analítico Limpio Puro)")
    print(f"{'='*85}\n")

    # Ordenar modelos por menor RMSE
    sorted_models = sorted(results.items(), key=lambda x: x[1])

    print(f"{'Ranking':<8} | {'Modelo':<20} | {'RMSE (rad)':<14} | {'RMSE (waves)':<14} | {'Ganancia vs CoG'}")
    print("-" * 80)
    print(f"{'Ref':<8} | {'CoG (Centro Grav.)':<20} | {rmse_cog:<14.4f} | {rmse_cog / (2 * np.pi):<14.4f} | {'Referencia'}")
    print("-" * 80)

    for rank, (m_tag, rmse_val) in enumerate(sorted_models, 1):
        diff_pct = (rmse_cog - rmse_val) / rmse_cog * 100.0
        sign = "+" if diff_pct > 0 else ""
        winner_mark = " ⭐ (SUPERÓ A CoG)" if diff_pct > 0 else ""
        print(f"{rank:<8} | {f'SpotNet {m_tag}':<20} | {rmse_val:<14.4f} | {rmse_val / (2 * np.pi):<14.4f} | {sign}{diff_pct:6.2f}%{winner_mark}")
    print("-" * 80)

    best_m, best_rmse = sorted_models[0]
    print(f"\n🏆 Mejor modelo SpotNet: SpotNet {best_m} con RMSE = {best_rmse:.4f} rad")
    if best_rmse < rmse_cog:
        print(f"   ¡SpotNet {best_m} superó a CoG por {((rmse_cog - best_rmse) / rmse_cog * 100):.2f}%!\n")
    else:
        print(f"   CoG retuvo la mejor precisión frente a todas las redes neuronales en esta prueba.\n")


if __name__ == '__main__':
    main()
