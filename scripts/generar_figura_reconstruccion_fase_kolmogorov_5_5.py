"""
scripts/generar_figura_reconstruccion_fase_kolmogorov_5_5.py

Genera la Figura 5.5c oficial para la Sección 5.5 de la Tesis:
"Inspección 2D de Reconstrucción de Frente de Onda bajo Turbulencia de Kolmogorov (D/r0 = 3.5)".

Cuadrícula 2x2 de alta resolución:
  (a) Frente de Onda Incidente Real phi_in(x,y) [rad]
  (b) Reconstrucción Modal CoG Clásico phi_rec,CoG(x,y) con error residual W_RMS
  (c) Reconstrucción Modal SpotNet-v25 phi_rec,v25(x,y) con error residual W_RMS
  (d) Mapa de Error Residual Diferencial |phi_in - phi_rec| [rad] comparativo
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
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
    zernike_noll_derivatives_cartesian
)
from functions.rms_phase_error import rms_phase_error
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from inferencia.model_spotnet_5C import SpotNet5C

NOLL_COEFFICIENTS = np.array([
    0.0, 0.448, 0.448, 0.0232, 0.0232, 0.0232, 0.00619, 0.00619, 0.00619, 0.00619
], dtype=np.float64)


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
        'win': int(data['win']) if 'win' in data else 40,
        'ax_list': data['ax_list'],
        'ay_list': data['ay_list']
    }


def main():
    print("=" * 86)
    print(" GENERANDO FIGURA 2x2 DE RECONSTRUCCIÓN DE FASE (D/r0 = 3.5)")
    print("=" * 86)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    m_path = os.path.join(base_dir, "spotnet_model_v25.pth")
    if not os.path.exists(m_path):
        m_path = os.path.join(base_dir, "inferencia", "spotnet_model_v25.pth")

    net_v25 = SpotNet5C().to(device)
    ckpt = torch.load(m_path, map_location=device)
    net_v25.load_state_dict(ckpt.get('model_state_dict', ckpt))
    net_v25.eval()

    p = cargar_referencias()
    Rnorm = p['total_w'] / 2.0

    x = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    y = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Rejilla de alta definición para evaluación (256x256)
    Neval = 256
    xe = np.linspace(-Rnorm, Rnorm, Neval)
    ye = np.linspace(-Rnorm, Rnorm, Neval)
    Xe, Ye = np.meshgrid(xe, ye)
    rhor_eval = np.sqrt(Xe**2 + Ye**2) / Rnorm
    thetar_eval = np.arctan2(Ye, Xe)
    mask_eval = (rhor_eval <= 1.0)

    Zgrid = zernike_noll_basis(rhor_eval, thetar_eval)
    A_recon = zernike_noll_derivatives_cartesian(p['cx_list'], p['cy_list'], Rnorm)

    # Precomputar bases en rejilla completa
    Z_full = np.zeros((10, p['Nsq'], p['Nsq']), dtype=np.float64)
    for m in range(2, 11):
        zb = zernike_noll_single_mode(rho, theta, m)
        zb[rho > 1.0] = 0.0
        Z_full[m - 1] = zb

    # Simular una atmósfera representativa con D/r0 = 3.5
    d_val = 3.5
    sigma_modes_lambda = np.sqrt(NOLL_COEFFICIENTS) * (d_val ** (5.0 / 6.0))
    rng = np.random.default_rng(2026)

    z_true_lambda = np.zeros(10)
    for m in range(1, 10):
        z_true_lambda[m] = rng.normal(0.0, sigma_modes_lambda[m])

    # Construir campo de fase
    Zab = np.zeros((p['Nsq'], p['Nsq']), dtype=np.float64)
    for m in range(1, 10):
        Zab += z_true_lambda[m] * Z_full[m]

    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, p['cx_list'], p['cy_list'], p['idx_central'],
        p['R'], p['nx'], p['ny'], p['s'], p['px'], p['py'], p['l']
    )
    phase_total[mask_total] += 2.0 * np.pi * Zab[mask_total]
    Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))
    If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, p['pad_factor'])

    # Ruido nominal
    np.random.seed(42)
    If_eval = apply_detector_noise(If_clean, Phi=5e8, t_exp=1.0, eta=0.7, sigma_read=30.0, N_FWC=30000.0)

    # Fase real de entrada
    phi_in = np.zeros(rhor_eval.shape, dtype=np.float64)
    for m in range(1, 10):
        phi_in += z_true_lambda[m] * Zgrid[..., m]
    phi_in *= 2.0 * np.pi
    phi_in[mask_eval] -= np.mean(phi_in[mask_eval])
    phi_in[~mask_eval] = np.nan

    # Pretracking
    dynamic_centers, _ = pretrack_vortex_patchnet(If_eval, p['ref_centroids'], device=str(device))

    # Reconstrucción CoG
    cog_c = locate_weighted_centroids(
        If_eval, ax_list=ax_list, ay_list=ay_list,
        Nx_pad=Nx_pad, Ny_pad=Ny_pad, win=p['win'],
        override_centers=dynamic_centers
    )
    delta_cog = cog_c - p['ref_centroids']
    s_cog = np.concatenate([
        2.0 * np.pi * delta_cog[:, 1] / Nx_pad,
        2.0 * np.pi * delta_cog[:, 0] / Ny_pad
    ])
    z_cog, _, _, _ = np.linalg.lstsq(A_recon, s_cog, rcond=None)
    Wrec_cog = np.sum(Zgrid * z_cog.reshape(1, 1, 10), axis=2)
    Wrec_cog[mask_eval] -= np.mean(Wrec_cog[mask_eval])
    err_cog, _, diff_cog = rms_phase_error(phi_in, Wrec_cog, mask=mask_eval, remove_piston=True)
    Wrec_cog[~mask_eval] = np.nan

    # Reconstrucción SpotNet-v25
    v25_c = locate_spotnet_centroids(
        If_eval, ax_list=ax_list, ay_list=ay_list,
        Nx_pad=Nx_pad, Ny_pad=Ny_pad, patch_size=128,
        model=net_v25, device=device,
        override_centers=dynamic_centers
    )
    delta_v25 = v25_c - p['ref_centroids']
    s_v25 = np.concatenate([
        2.0 * np.pi * delta_v25[:, 1] / Nx_pad,
        2.0 * np.pi * delta_v25[:, 0] / Ny_pad
    ])
    z_v25, _, _, _ = np.linalg.lstsq(A_recon, s_v25, rcond=None)
    Wrec_v25 = np.sum(Zgrid * z_v25.reshape(1, 1, 10), axis=2)
    Wrec_v25[mask_eval] -= np.mean(Wrec_v25[mask_eval])
    err_v25, _, diff_v25 = rms_phase_error(phi_in, Wrec_v25, mask=mask_eval, remove_piston=True)
    Wrec_v25[~mask_eval] = np.nan

    print(f"Error CoG:        {err_cog:.4f} rad")
    print(f"Error SpotNet-v25: {err_v25:.4f} rad")
    ganancia = ((err_cog - err_v25) / err_cog) * 100.0
    print(f"Mejora SpotNet-v25: +{ganancia:.2f}%")

    # -------------------------------------------------------------------------
    # GENERAR FIGURA 2x2 DE MAPAS DE FASE
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))

    # Rango de escala común para las 3 fases
    vmin_phase = np.nanmin(phi_in)
    vmax_phase = np.nanmax(phi_in)

    # (a) Fase Incidente
    im0 = axes[0, 0].imshow(phi_in, cmap='jet', origin='lower', vmin=vmin_phase, vmax=vmax_phase)
    axes[0, 0].set_title(r"(a) Frente de Onda Incidente $\phi_{\mathrm{in}}(x,y)$" + f"\nKolmogorov ($D/r_0 = {d_val}$)", fontsize=11.5, fontweight='bold')
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04).set_label("Fase [rad]", fontsize=10, fontweight='bold')

    # (b) Reconstrucción CoG
    im1 = axes[0, 1].imshow(Wrec_cog, cmap='jet', origin='lower', vmin=vmin_phase, vmax=vmax_phase)
    axes[0, 1].set_title(f"(b) Reconstrucción CoG Clásico\n$W_{{\\mathrm{{RMS}}}} = {err_cog:.4f}\\,\\mathrm{{rad}}$", fontsize=11.5, fontweight='bold')
    axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04).set_label("Fase [rad]", fontsize=10, fontweight='bold')

    # (c) Reconstrucción SpotNet-v25
    im2 = axes[1, 0].imshow(Wrec_v25, cmap='jet', origin='lower', vmin=vmin_phase, vmax=vmax_phase)
    axes[1, 0].set_title(f"(c) Reconstrucción SpotNet-v25 (Propuesto)\n$W_{{\\mathrm{{RMS}}}} = {err_v25:.4f}\\,\\mathrm{{rad}}$ (Mejora: +{ganancia:.1f}%)", fontsize=11.5, fontweight='bold')
    axes[1, 0].set_xticks([]); axes[1, 0].set_yticks([])
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04).set_label("Fase [rad]", fontsize=10, fontweight='bold')

    # (d) Comparativa de Error Residual Diferencial
    diff_map = np.abs(diff_cog) - np.abs(diff_v25)  # Positivo donde SpotNet tiene menor error
    diff_map[~mask_eval] = np.nan
    vlim_diff = np.nanmax(np.abs(diff_map))
    im3 = axes[1, 1].imshow(diff_map, cmap='RdYlGn', origin='lower', vmin=-vlim_diff, vmax=vlim_diff)
    axes[1, 1].set_title("(d) Ganancia Local: $|e_{\\mathrm{CoG}}| - |e_{\\mathrm{v25}}|$\nVerde = SpotNet-v25 más preciso", fontsize=11.5, fontweight='bold')
    axes[1, 1].set_xticks([]); axes[1, 1].set_yticks([])
    cbar3 = plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)
    cbar3.set_label("Reducción de Error [rad]", fontsize=10, fontweight='bold')

    plt.tight_layout()
    out_png = os.path.join(base_dir, "figura_5_5_reconstruccion_fase_2d_dr0_3.5.png")
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[Guardado]: {out_png}")


if __name__ == '__main__':
    main()

