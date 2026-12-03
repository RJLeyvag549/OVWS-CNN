"""
scripts/generar_barras_modales_kolmogorov_5_5.py

Genera la Figura 5.5c para la Sección 5.5 de la Tesis:
"Descomposición Espectral del Error Residual por Modo de Zernike (Z2 a Z10)
bajo Turbulencia de Kolmogorov Fuerte (D/r0 = 3.5) con Corrección de Tip/Tilt".

Protocolo:
  - N = 20 realizaciones Monte Carlo estocásticas independientes.
  - Tip/Tilt filtrado al 10% (simulando compensación previa por espejo rápido Tip/Tilt).
  - Modos Z4 a Z10 activos simultáneamente con varianza exacta de Noll (1976).
  - Ruido CMOS nominal calibrado (Phi = 5e8, t_exp = 1.0s, sigma_read = 30e-, N_FWC = 30000e-).
  - Comparativa directa: CoG Clásico vs SpotNet-v25 (Propuesto).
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
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from inferencia.model_spotnet_5C import SpotNet5C

NOLL_COEFFICIENTS = np.array([
    0.0,      # Z1
    0.448,    # Z2
    0.448,    # Z3
    0.0232,   # Z4
    0.0232,   # Z5
    0.0232,   # Z6
    0.00619,  # Z7
    0.00619,  # Z8
    0.00619,  # Z9
    0.00619   # Z10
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
    print(" EVALUACIÓN ESPECTRAL MODAL BAJO TURBULENCIA KOLMOGOROV (D/r0 = 3.5)")
    print(" CORRECCIÓN DE TIP/TILT (HIGH-ORDER ABERRATIONS DOMINANCE)")
    print("=" * 86)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo: {device}")

    # Cargar SpotNet-v25
    m_path = os.path.join(base_dir, "spotnet_model_v25.pth")
    if not os.path.exists(m_path):
        m_path = os.path.join(base_dir, "inferencia", "spotnet_model_v25.pth")

    net_v25 = SpotNet5C().to(device)
    ckpt = torch.load(m_path, map_location=device)
    net_v25.load_state_dict(ckpt.get('model_state_dict', ckpt))
    net_v25.eval()
    print(f"Modelo cargado: {os.path.basename(m_path)}")

    p = cargar_referencias()
    Rnorm = p['total_w'] / 2.0

    x = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    y = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Rejilla Nsq x Nsq precomputada
    Z_full = np.zeros((10, p['Nsq'], p['Nsq']), dtype=np.float64)
    for m in range(2, 11):
        zb = zernike_noll_single_mode(rho, theta, m)
        zb[rho > 1.0] = 0.0
        Z_full[m - 1] = zb

    A_recon = zernike_noll_derivatives_cartesian(p['cx_list'], p['cy_list'], Rnorm)

    d_val = 3.5
    N_iter = 20
    sigma_modes_lambda = np.sqrt(NOLL_COEFFICIENTS) * (d_val ** (5.0 / 6.0))

    # Factor de atenuación para Tip/Tilt (10% residual tras AO Tip/Tilt Mirror)
    tip_tilt_factor = 0.10

    err_cog_modes = np.zeros((N_iter, 9))
    err_v25_modes = np.zeros((N_iter, 9))

    print(f"\nEjecutando {N_iter} realizaciones Monte Carlo con D/r0 = {d_val}...")

    for it in range(N_iter):
        seed_atm = 5500 + it * 71
        rng = np.random.default_rng(seed_atm)

        z_true_lambda = np.zeros(10)
        # Z2, Z3 atenuados por Tip/Tilt Mirror
        z_true_lambda[1] = rng.normal(0.0, sigma_modes_lambda[1] * tip_tilt_factor)
        z_true_lambda[2] = rng.normal(0.0, sigma_modes_lambda[2] * tip_tilt_factor)

        # Z4 a Z10 con plena fuerza de Kolmogorov
        for m in range(3, 10):
            z_true_lambda[m] = rng.normal(0.0, sigma_modes_lambda[m])

        # Convertir a radianes de fase incidente (coeficientes teóricos exactos)
        z_true_rad = 2.0 * np.pi * z_true_lambda

        # Síntesis de fase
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

        # Inyección de Ruido CMOS Nominal
        np.random.seed(seed_atm + 99)
        torch.manual_seed(seed_atm + 99)
        If_eval = apply_detector_noise(If_clean, Phi=5e8, t_exp=1.0, eta=0.7, sigma_read=30.0, N_FWC=30000.0)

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
        z_rec_cog, _, _, _ = np.linalg.lstsq(A_recon, s_cog, rcond=None)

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
        z_rec_v25, _, _, _ = np.linalg.lstsq(A_recon, s_v25, rcond=None)

        # Calcular error absoluto por modo en radianes (Z2..Z10 corresponden a índices 1..9)
        err_cog_modes[it, :] = np.abs(z_rec_cog[1:10] - z_true_rad[1:10])
        err_v25_modes[it, :] = np.abs(z_rec_v25[1:10] - z_true_rad[1:10])

    # Promedios y desviaciones estándar
    mean_cog = np.mean(err_cog_modes, axis=0)
    std_cog  = np.std(err_cog_modes, axis=0)

    mean_v25 = np.mean(err_v25_modes, axis=0)
    std_v25  = np.std(err_v25_modes, axis=0)

    mode_names = [
        "Z2 (Tip X)", "Z3 (Tilt Y)", "Z4 (Defocus)",
        "Z5 (Astig O)", "Z6 (Astig V)", "Z7 (Coma H)",
        "Z8 (Coma V)", "Z9 (Tref O)", "Z10 (Tref V)"
    ]

    print("\n" + "=" * 80)
    print(f"{'Modo de Zernike':<16} | {'CoG Error (rad)':<18} | {'SpotNet-v25 (rad)':<18} | {'Mejora'}")
    print("-" * 80)
    for i, name in enumerate(mode_names):
        gan = ((mean_cog[i] - mean_v25[i]) / mean_cog[i]) * 100.0 if mean_cog[i] > 0 else 0
        signo = "+" if gan >= 0 else ""
        print(f"{name:<16} | {mean_cog[i]:.4f} ± {std_cog[i]:.4f}  | {mean_v25[i]:.4f} ± {std_v25[i]:.4f}  | {signo}{gan:.1f}%")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # GENERAR GRÁFICO DE BARRAS
    # -------------------------------------------------------------------------
    labels = ["Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8", "Z9", "Z10"]
    x = np.arange(len(labels))
    width = 0.38

    plt.figure(figsize=(11, 5.8))
    plt.bar(x - width/2, mean_cog, width, yerr=std_cog, capsize=4,
            label='CoG Clásico', color='#2CA02C', alpha=0.85, edgecolor='black')
    plt.bar(x + width/2, mean_v25, width, yerr=std_v25, capsize=4,
            label='SpotNet-v25 (Propuesto)', color='#1F77B4', alpha=0.85, edgecolor='black')

    plt.title(f"Error Residual por Modo de Zernike bajo Turbulencia de Kolmogorov ($D/r_0 = {d_val}$)\n"
              r"Régimen de Óptica Adaptativa (Tip/Tilt Filtrado al 10%) | $N = 20$ realizaciones Monte Carlo",
              fontsize=11.5, fontweight='bold', pad=12)
    plt.xlabel("Modos de Zernike (Noll 2 a 10)", fontsize=11, fontweight='bold')
    plt.ylabel(r"Error Absoluto de Coeficiente $|\hat{a}_j - a_j|$ [rad]", fontsize=11, fontweight='bold')
    plt.xticks(x, labels, fontsize=10.5, fontweight='bold')
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.legend(fontsize=10.5, frameon=True)
    plt.tight_layout()

    out_png = os.path.join(base_dir, "grafico_barras_modos_kolmogorov_dr0_3.5.png")
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"\n[Guardado]: {out_png}")


if __name__ == '__main__':
    main()

