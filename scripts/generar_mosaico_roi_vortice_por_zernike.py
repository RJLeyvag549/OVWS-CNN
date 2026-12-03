"""
scripts/generar_mosaico_roi_vortice_por_zernike.py

Genera la Figura 5.3 definitiva para el informe/tesis:
Mosaico 3x3 de los 9 modos de Zernike (Z2 a Z10) en la subapertura central (#10, r=0).

Diseño optimizado para publicación:
  - Formato compacto (11x11 pulgadas).
  - Recorte ROI enfocado (70x70 px) centrado en el vórtice.
  - Tipografía grande, nítida y legible.
  - Compara la posición analítica exacta (Cruz Cyan) vs CoG tradicional (Punto Verde).
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.zernike_noll import zernike_noll_single_mode, zernike_noll_derivatives_cartesian


# Amplitudes moderadas estructuradas por orden radial
MODES_SPECS = {
    # Orden 1: Inclinaciones (Tip / Tilt)
    2:  {"name": "Tip (Inclinación X)",      "sym": "Z2",  "order": 1, "amp": 3.50},
    3:  {"name": "Tilt (Inclinación Y)",     "sym": "Z3",  "order": 1, "amp": 3.50},

    # Orden 2: Desenfoque y Astigmatismos
    4:  {"name": "Defocus (Desenfoque)",     "sym": "Z4",  "order": 2, "amp": 1.80},
    5:  {"name": "Astigmatismo Oblicuo",     "sym": "Z5",  "order": 2, "amp": 1.80},
    6:  {"name": "Astigmatismo Vertical",    "sym": "Z6",  "order": 2, "amp": 1.80},

    # Orden 3: Comas y Trefoils
    7:  {"name": "Coma Horizontal",          "sym": "Z7",  "order": 3, "amp": 1.10},
    8:  {"name": "Coma Vertical",            "sym": "Z8",  "order": 3, "amp": 1.10},
    9:  {"name": "Trefoil Oblicuo",          "sym": "Z9",  "order": 3, "amp": 1.10},
    10: {"name": "Trefoil Vertical",         "sym": "Z10", "order": 3, "amp": 1.10},
}


def main():
    print("=" * 82)
    print(" GENERADOR FIGURA 5.3: MOSAICO ROI 3x3 DE ALTA LEGIBILIDAD (Z2 A Z10)")
    print("=" * 82)

    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        print(f"Error: {ref_file} no encontrado.")
        sys.exit(1)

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
    win           = int(data['win']) if 'win' in data else 40
    ax_list       = data['ax_list']
    ay_list       = data['ay_list']

    Rnorm = total_w / 2.0
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Subapertura central (#10, índice 9)
    subap_plot = 9

    # Tamaño de figura compacto y equilibrado para tesis
    fig, axes = plt.subplots(3, 3, figsize=(11, 11.5))
    axes = axes.flatten()

    # Recorte enfocado al vórtice (70x70 px)
    patch_size = 70
    half_patch = patch_size // 2

    A_cart = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)

    print(f"\n{'Modo':<6} | {'Nombre':<24} | {'Amp (λ)':<8} | {'GT (dy, dx)':<16} | {'CoG (dy, dx)':<16} | {'Error Δ':<10}")
    print("-" * 86)

    for idx, (m, spec) in enumerate(MODES_SPECS.items()):
        amp = spec["amp"]

        # 1. Fase base
        phase_total, mask_total, _, _ = subaperture_grating_phase(
            X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
        )

        # 2. Inyección modal
        Zab = amp * zernike_noll_single_mode(rho, theta, m)
        Zab[rho > 1] = 0
        phase_total[mask_total] += 2.0 * np.pi * Zab[mask_total]
        Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))

        # 3. Propagación Fraunhofer
        If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

        # 4. Ground Truth analítico
        z_vec = np.zeros(10)
        z_vec[m - 1] = 2.0 * np.pi * amp
        grad_W = A_cart @ z_vec
        gt_dy = (grad_W[19 + subap_plot] * Ny_pad) / (2.0 * np.pi)
        gt_dx = (grad_W[subap_plot] * Nx_pad) / (2.0 * np.pi)
        true_pos = [ref_centroids[subap_plot, 0] + gt_dy, ref_centroids[subap_plot, 1] + gt_dx]

        # 5. Medición CoG en ventana fija
        meas_cog = locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, win)
        cog_pos = meas_cog[subap_plot]

        # Recorte centrado en la referencia estática
        cy_ref = int(np.round(ref_centroids[subap_plot, 0]))
        cx_ref = int(np.round(ref_centroids[subap_plot, 1]))
        r0 = cy_ref - half_patch
        r1 = cy_ref + half_patch
        c0 = cx_ref - half_patch
        c1 = cx_ref + half_patch

        roi_img = If[r0:r1, c0:c1].copy()
        if np.max(roi_img) > 0:
            roi_img = roi_img / np.max(roi_img)

        # Coordenadas locales en el parche
        gt_loc   = [true_pos[0] - r0, true_pos[1] - c0]
        cog_loc  = [cog_pos[0] - r0, cog_pos[1] - c0]

        delta_cog = np.sqrt((cog_pos[0] - true_pos[0])**2 + (cog_pos[1] - true_pos[1])**2)
        cog_dy = cog_pos[0] - ref_centroids[subap_plot, 0]
        cog_dx = cog_pos[1] - ref_centroids[subap_plot, 1]

        print(f"{spec['sym']:<6} | {spec['name']:<24} | {amp:+.2f}λ   | ({gt_dy:+5.2f}, {gt_dx:+5.2f})   | ({cog_dy:+5.2f}, {cog_dx:+5.2f})   | {delta_cog:5.2f} px")

        ax = axes[idx]
        ax.imshow(roi_img, origin='lower', cmap='inferno')

        # Marcadores bien proporcionados
        ax.plot(gt_loc[1], gt_loc[0], 'c+', markersize=14, mew=2.4, label='Centro Analítico Exacto' if idx == 0 else "")
        ax.plot(cog_loc[1], cog_loc[0], 'go', markersize=7, mew=1.5,
                markerfacecolor='lime', markeredgecolor='black',
                label='Centroide de Intensidad (CoG)' if idx == 0 else "")

        # Título grande y destacado
        ax.set_title(
            f"{spec['sym']}: {spec['name']}\n"
            f"Amp={amp:+.2f}$\\lambda$ | $\\Delta = {delta_cog:.2f}$ px",
            fontsize=12.0, fontweight='bold', pad=6
        )
        ax.set_xticks([])
        ax.set_yticks([])

    print("=" * 86)

    plt.suptitle(
        "Deformación de la Corona Anular y Sesgo CoG por Modo de Zernike (SubAp Central #10)\n"
        "[Cruz Cyan: Posición Analítica Exacta | Punto Verde: Estimación CoG en Ventana Fija]",
        fontsize=13.5, fontweight='bold', y=0.99
    )
    fig.legend(loc='lower center', ncol=2, fontsize=11.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()

    out_file = os.path.join(base_dir, "mosaico_deformacion_roi_zernike_puro.png")
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"\n[Guardado exitosamente]: {out_file}")


if __name__ == '__main__':
    main()
