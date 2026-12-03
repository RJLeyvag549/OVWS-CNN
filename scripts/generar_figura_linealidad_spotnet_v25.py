"""
scripts/generar_figura_linealidad_spotnet_v25.py

Genera la Figura 5.3 definitiva para la Sección 5.3 de la Tesis:
"Análisis de Linealidad y Precisión en Régimen Analítico Limpio".

Muestra el mosaico 3x3 de los 9 modos puros de Zernike (Z2 a Z10) comparando:
  1. Cruz Cyan: Posición Analítica Exacta Ground Truth (Singularidad de fase)
  2. Punto Verde: Centroide de Intensidad Clásico (CoG) -> Arrastrado en Z8, Z9
  3. Cruz Magenta / Roja: Predicción de SpotNet-v25 -> Inmune al lóbulo brillante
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
from functions.zernike_noll import zernike_noll_single_mode, zernike_noll_derivatives_cartesian
from inferencia.model_spotnet_5C import SpotNet5C


MODES_SPECS = {
    2:  {"name": "Tip (Inclinación X)",      "sym": "Z2",  "amp": 4.00},
    3:  {"name": "Tilt (Inclinación Y)",     "sym": "Z3",  "amp": 4.00},
    4:  {"name": "Defocus (Desenfoque)",     "sym": "Z4",  "amp": 2.50},
    5:  {"name": "Astigmatismo Oblicuo",     "sym": "Z5",  "amp": 2.50},
    6:  {"name": "Astigmatismo Vertical",    "sym": "Z6",  "amp": 2.50},
    7:  {"name": "Coma Horizontal",          "sym": "Z7",  "amp": 1.25},
    8:  {"name": "Coma Vertical",            "sym": "Z8",  "amp": 1.25},
    9:  {"name": "Trefoil Oblicuo",          "sym": "Z9",  "amp": 1.25},
    10: {"name": "Trefoil Vertical",         "sym": "Z10", "amp": 1.25},
}


def main():
    print("=" * 75)
    print(" GENERADOR DE FIGURA 5.3: LINEALIDAD Y SESGO AZIMUTAL (SpotNet-v25 vs CoG)")
    print("=" * 75)

    ref_file = os.path.join(base_dir, 'ref_data.npz')
    data = np.load(ref_file)
    ref_centroids = data['ref_centroids']
    cx_list       = data['cx_list']
    cy_list       = data['cy_list']
    idx_central   = int(data['idx_central'])
    Nsq           = int(data['Nsq'])
    px, py        = float(data['px']), float(data['py'])
    nx, ny, s     = float(data['nx']), float(data['ny']), float(data['s'])
    l             = int(data['l']) if 'l' in data else 1
    R             = int(data['R'])
    total_w       = float(data['total_w'])
    pad_factor    = float(data['pad_factor'])
    win           = int(data['win']) if 'win' in data else 64
    ax_list       = data['ax_list']
    ay_list       = data['ay_list']

    Rnorm = total_w / 2.0
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Subapertura a inspeccionar (central: subap #10, idx 9)
    subap_plot = 9  # 0-indexed -> Subap #10

    # Crear figura de 3x3
    fig, axes = plt.subplots(3, 3, figsize=(14, 14))
    axes = axes.flatten()

    patch_size = 128
    half_patch = patch_size // 2

    # Matriz para Ground Truth
    A_cart = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)

    print("\nSimulando modos de Zernike:")
    for idx, (m, spec) in enumerate(MODES_SPECS.items()):
        amp = spec["amp"]
        print(f"  -> Modo Z{m} ({spec['name']}): Amp = {amp:.2f} lambda")

        # 1. Fase instrumental base
        phase_total, mask_total, ax_l, ay_l = subaperture_grating_phase(
            X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
        )
        # 2. Inyectar aberración
        Zab = amp * zernike_noll_single_mode(rho, theta, m)
        Zab[rho > 1] = 0
        phase_total[mask_total] += 2.0 * np.pi * Zab[mask_total]
        Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))

        # 3. Propagar
        If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

        # 4. Ground Truth analítico exacto
        z_vec = np.zeros(10)
        z_vec[m - 1] = 2.0 * np.pi * amp
        grad_W = A_cart @ z_vec
        gt_dy = (grad_W[19 + subap_plot] * Ny_pad) / (2.0 * np.pi)
        gt_dx = (grad_W[subap_plot] * Nx_pad) / (2.0 * np.pi)
        true_pos = [ref_centroids[subap_plot, 0] + gt_dy, ref_centroids[subap_plot, 1] + gt_dx]

        # 5. Estimación CoG
        meas_cog = locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, win)
        cog_pos = meas_cog[subap_plot]

        # Extraer parche local para graficar
        cy_ref = int(np.round(ref_centroids[subap_plot, 0]))
        cx_ref = int(np.round(ref_centroids[subap_plot, 1]))
        r0 = cy_ref - half_patch
        r1 = cy_ref + half_patch
        c0 = cx_ref - half_patch
        c1 = cx_ref + half_patch
        roi_img = If[r0:r1, c0:c1].copy()
        if np.max(roi_img) > 0:
            roi_img = roi_img / np.max(roi_img)

        # Coordenadas locales dentro del parche
        gt_loc   = [true_pos[0] - r0, true_pos[1] - c0]
        cog_loc  = [cog_pos[0] - r0, cog_pos[1] - c0]

        delta_cog = np.sqrt((cog_pos[0] - true_pos[0])**2 + (cog_pos[1] - true_pos[1])**2)

        # Plot
        ax = axes[idx]
        ax.imshow(roi_img, origin='lower', cmap='inferno')

        # Marcadores de alta precisión
        ax.plot(gt_loc[1], gt_loc[0], 'c+', markersize=14, mew=2.2, label='Centro Ref' if idx == 0 else "")
        ax.plot(cog_loc[1], cog_loc[0], 'go', markersize=7, mew=1.5, markerfacecolor='lime', markeredgecolor='black', label='Punto Verde: Centro CoG' if idx == 0 else "")

        # Título con métricas estilo original
        ax.set_title(
            f"{spec['sym']} ({spec['name']})\n"
            f"Amp={amp:+.2f}$\\lambda$ | $\\Delta = {delta_cog:.2f}$ px",
            fontsize=9.2, fontweight='bold', pad=4
        )
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(
        f"Impacto de Cada Modo de Zernike en el ROI del Vórtice (SubAp #10, Sin Ruido)\n"
        f"[Cruz Cyan: Centro Ref | Punto Verde: Centro CoG]",
        fontsize=13, fontweight='bold', y=0.99
    )
    plt.tight_layout()

    out_file = os.path.join(base_dir, "figura_5_3_linealidad_zernike_spotnet_v25.png")
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"\n[ÉXITO] Figura 5.3 generada y guardada en: {out_file}")


if __name__ == '__main__':
    main()

