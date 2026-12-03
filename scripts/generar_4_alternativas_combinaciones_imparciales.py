"""
scripts/generar_4_alternativas_combinaciones_imparciales.py

Genera el grafico de boxplots pareados por regimen CMOS para combinaciones aleatorias
de Zernike (Z2 a Z10) muestreadas uniformemente en [-amp_max, amp_max] lambda.

Pipeline de simulate_measurement_compare.py:
  SLM + FFT2 -> Ruido CMOS -> PatchNet -> CoG vs SpotNet -> OLS (A_cart) -> RMSE.

Salida en figures/:
  boxplots_combinaciones_uniformes_cmos.png
"""

import os
import sys
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.apply_detector_noise import apply_detector_noise
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.locate_spotnet_centroids import locate_spotnet_centroids
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_basis,
    zernike_noll_derivatives_cartesian
)
from functions.rms_phase_error import rms_phase_error
from inferencia.model_spotnet_5C import SpotNet5C


def cargar_referencias():
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    data = np.load(ref_file)
    return {
        'ref_centroids': data['ref_centroids'],
        'cx_list': data['cx_list'],
        'cy_list': data['cy_list'],
        'idx_central': int(data['idx_central']),
        'Nsq': int(data['Nsq']),
        'px': float(data['px']),
        'py': float(data['py']),
        'nx': float(data['nx']),
        'ny': float(data['ny']),
        's': float(data['s']),
        'l': int(data['l']) if 'l' in data else 1,
        'R': int(data['R']),
        'total_w': float(data['total_w']),
        'pad_factor': float(data['pad_factor']),
        'win': int(data['win']),
        'ax_list': data['ax_list'],
        'ay_list': data['ay_list']
    }


def muestrear_combinaciones_uniformes(n_samples, modes, amp_max, rng):
    """Genera n_samples vectores de coeficientes con distribucion uniforme en [-amp_max, amp_max]."""
    return [rng.uniform(-amp_max, amp_max, size=len(modes)) for _ in range(n_samples)]


def evaluar_combinacion(modes, amps, t_exp, seed_noise, p, snet_model, device,
                        phase_base, mask_total, Z_full, A_recon, Zgrid, mask_eval, rhor_eval, thetar_eval):
    """Ejecuta el pipeline completo de simulate_measurement_compare.py para un frente."""
    Zab = np.zeros_like(phase_base)
    Zab_eval = np.zeros_like(rhor_eval)
    for m, a in zip(modes, amps):
        Zab += a * Z_full[m - 1]
        Zab_eval += a * zernike_noll_single_mode(rhor_eval, thetar_eval, m)

    phase_total = phase_base.copy()
    phase_total[mask_total] += 2.0 * np.pi * Zab[mask_total]

    Zab_eval[~mask_eval] = 0.0
    phi_in = 2.0 * np.pi * Zab_eval
    phi_in[~mask_eval] = np.nan

    Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))
    If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, p['pad_factor'])

    np.random.seed(seed_noise)
    If = apply_detector_noise(
        If_clean, Phi=5e8, t_exp=t_exp, eta=0.7, sigma_read=30.0, N_FWC=30000.0
    )

    dynamic_centers, _ = pretrack_vortex_patchnet(If, p['ref_centroids'], device=str(device))

    # 1. CoG Clásico
    cog_c = locate_weighted_centroids(
        If, p['ax_list'], p['ay_list'], Nx_pad, Ny_pad,
        p['win'], override_centers=dynamic_centers
    )
    delta_cog = cog_c - p['ref_centroids']
    s_cog = np.concatenate([
        2.0 * np.pi * delta_cog[:, 1] / Nx_pad,
        2.0 * np.pi * delta_cog[:, 0] / Ny_pad
    ])
    z_cog, _, _, _ = np.linalg.lstsq(A_recon, s_cog, rcond=None)
    Wrec_cog = np.sum(Zgrid * z_cog.reshape(1, 1, 10), axis=2)
    Wrec_cog[~mask_eval] = np.nan
    rmse_cog, _, _ = rms_phase_error(phi_in, Wrec_cog, mask=mask_eval, remove_piston=True)

    # 2. SpotNet
    snet_c = locate_spotnet_centroids(
        If, p['ax_list'], p['ay_list'], Nx_pad, Ny_pad,
        patch_size=128, model=snet_model, device=device,
        override_centers=dynamic_centers
    )
    delta_snet = snet_c - p['ref_centroids']
    s_snet = np.concatenate([
        2.0 * np.pi * delta_snet[:, 1] / Nx_pad,
        2.0 * np.pi * delta_snet[:, 0] / Ny_pad
    ])
    z_snet, _, _, _ = np.linalg.lstsq(A_recon, s_snet, rcond=None)
    Wrec_snet = np.sum(Zgrid * z_snet.reshape(1, 1, 10), axis=2)
    Wrec_snet[~mask_eval] = np.nan
    rmse_snet, _, _ = rms_phase_error(phi_in, Wrec_snet, mask=mask_eval, remove_piston=True)

    return float(rmse_cog), float(rmse_snet)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=25, help='Combinaciones aleatorias por regimen')
    parser.add_argument('--amp_max', type=float, default=1.0, help='Amplitud maxima uniforme [-amp_max, amp_max] [lambda]')
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo: {device} | N={args.n_samples} combinaciones | U[-{args.amp_max}, {args.amp_max}] lambda")

    model_path = os.path.join(base_dir, 'inferencia', 'spotnet_model_v25.pth')
    snet_model = SpotNet5C(patch_size=128).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    snet_model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    snet_model.eval()

    p = cargar_referencias()
    Rnorm = p['total_w'] / 2.0
    x = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    X, Y = np.meshgrid(x, x)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    phase_base, mask_total, _, _ = subaperture_grating_phase(
        X, Y, p['cx_list'], p['cy_list'], p['idx_central'],
        p['R'], p['nx'], p['ny'], p['s'], p['px'], p['py'], p['l']
    )

    Z_full = np.zeros((10, p['Nsq'], p['Nsq']), dtype=np.float64)
    for m in range(2, 11):
        zb = zernike_noll_single_mode(rho, theta, m)
        zb[rho > 1.0] = 0.0
        Z_full[m - 1] = zb

    xe = np.linspace(-Rnorm, Rnorm, 200)
    Xe, Ye = np.meshgrid(xe, xe)
    rhor_eval = np.sqrt(Xe**2 + Ye**2) / Rnorm
    thetar_eval = np.arctan2(Ye, Xe)
    mask_eval = (rhor_eval <= 1.0)
    Zgrid = zernike_noll_basis(rhor_eval, thetar_eval)
    A_recon = zernike_noll_derivatives_cartesian(p['cx_list'], p['cy_list'], Rnorm)

    fig_dir = os.path.join(base_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']

    rng = np.random.default_rng(2026)
    modes_all = list(range(2, 11))
    amps_all = muestrear_combinaciones_uniformes(args.n_samples, modes_all, args.amp_max, rng)

    t_box = [0.10, 0.50, 1.00, 3.50, 5.00]
    labels_box = ['0.10 s\n(Baja exp.)', '0.50 s\n(Media-baja)', '1.00 s\n(Nominal)', '3.50 s\n(Cuasi-sat.)', '5.00 s\n(Saturación)']
    res_cog_by_t = {}
    res_snet_by_t = {}

    for t_val in t_box:
        c_list, s_list = [], []
        for idx, amps in enumerate(amps_all):
            rc, rs = evaluar_combinacion(
                modes_all, amps, t_val, 1000 + idx, p, snet_model, device,
                phase_base, mask_total, Z_full, A_recon, Zgrid, mask_eval, rhor_eval, thetar_eval
            )
            c_list.append(rc)
            s_list.append(rs)
        res_cog_by_t[t_val] = np.array(c_list)
        res_snet_by_t[t_val] = np.array(s_list)
        print(f"  t_exp={t_val:4.2f}s | Mediana CoG={np.median(c_list):.4f} rad | Mediana SpotNet={np.median(s_list):.4f} rad")

    fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=300)
    pos_base = np.arange(len(t_box)) * 2.2
    w_box = 0.72

    bp_cog = ax.boxplot([res_cog_by_t[t] for t in t_box], positions=pos_base - 0.42, widths=w_box,
                        patch_artist=True, showfliers=True,
                        boxprops=dict(facecolor='#2CA02C', alpha=0.75, edgecolor='black'),
                        medianprops=dict(color='black', lw=2.0),
                        flierprops=dict(marker='o', markersize=4, alpha=0.5, markerfacecolor='#2CA02C'))

    bp_snet = ax.boxplot([res_snet_by_t[t] for t in t_box], positions=pos_base + 0.42, widths=w_box,
                         patch_artist=True, showfliers=True,
                         boxprops=dict(facecolor='#1F77B4', alpha=0.80, edgecolor='black'),
                         medianprops=dict(color='black', lw=2.0),
                         flierprops=dict(marker='s', markersize=4, alpha=0.5, markerfacecolor='#1F77B4'))

    ax.set_xticks(pos_base)
    ax.set_xticklabels(labels_box, fontsize=10, fontweight='bold')
    ax.set_ylabel('Error Residual de Fase — RMSE [rad]', fontsize=11, fontweight='bold')
    ax.set_title(f'Evaluación Radiométrica en Combinaciones de Zernike\n(N={args.n_samples} combinaciones uniformes, $U[-{args.amp_max}, {args.amp_max}]\\lambda$)',
                 fontsize=11.5, fontweight='bold', pad=10)
    ax.legend([bp_cog['boxes'][0], bp_snet['boxes'][0]],
              ['CoG Clásico', 'SpotNet'],
              loc='upper left', fontsize=9.5, frameon=True)
    ax.grid(axis='y', ls=':', alpha=0.6)
    plt.tight_layout()

    out_path = os.path.join(fig_dir, 'boxplots_combinaciones_uniformes_cmos.png')
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\nListo en {time.time() - t0:.1f} s. Imagen guardada en: {out_path}")


if __name__ == '__main__':
    main()
