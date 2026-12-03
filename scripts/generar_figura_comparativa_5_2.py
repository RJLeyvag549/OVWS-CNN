"""
scripts/generar_figura_comparativa_5_2.py

Genera la Figura 5.2 de la tesis: Comparativa directa de Pre-seguimiento:
  Panel A: Ventana Estática (Sin Pre-track) -> Truncamiento / Pérdida del vórtice
  Panel B: Algoritmo Húngaro -> Colapso topológico / Asignación cruzada (crosstalk)
  Panel C: PatchNet Holístico -> Centrado dinámico correcto y continuo

Permite configurar cualquier combinación de Zernike (por defecto el caso extremo Z2=5.0, Z3=-4.2
o el clásico caso de colisión de Reporte 17: Z3=-3.5, Z6=2.5, Z8=3.5).
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.apply_detector_noise import apply_detector_noise
from functions.pretrack_vortex_hungarian import pretrack_vortex_hungarian
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from functions.locate_spotnet_centroids import locate_spotnet_centroids
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.zernike_noll import zernike_noll_single_mode, zernike_noll_derivatives_cartesian
from functions.rms_phase_error import rms_phase_error
from inferencia.model_spotnet_5C import SpotNet5C


def main():
    parser = argparse.ArgumentParser(description="Generador de Figura 5.2: Comparativa de Pre-seguimiento.")
    parser.add_argument('--modes', nargs='+', type=int, default=[2, 3], help="Modos Zernike (ej. 2 3)")
    parser.add_argument('--amps', nargs='+', type=float, default=[5.0, -4.2], help="Amplitudes en lambda (ej. 5.0 -4.2)")
    parser.add_argument('--noise', action='store_true', help="Aplica ruido CMOS nominal")
    parser.add_argument('--save', type=str, default="figura_5_2_comparativa_pretracking.png", help="Nombre del archivo de salida")
    args = parser.parse_args()

    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        print("Error: ref_data.npz no encontrado.")
        return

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

    # 1. Simulación física
    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )
    Zab = np.zeros(rho.shape, dtype=float)
    for m, a in zip(args.modes, args.amps):
        Zab += a * zernike_noll_single_mode(rho, theta, m)
    Zab[rho > 1] = 0

    phase_total[mask_total] += 2.0 * np.pi * Zab[mask_total]
    Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))
    If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    if args.noise:
        If = apply_detector_noise(If, Phi=5e8, t_exp=1.0, eta=0.7, sigma_read=30.0, N_FWC=30000.0)

    # Ground Truth analítico
    A_cart = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)
    z_vector = np.zeros(10, dtype=np.float64)
    for m, a in zip(args.modes, args.amps):
        if 1 <= m <= 10:
            z_vector[m - 1] = 2.0 * np.pi * a
    grad_W = A_cart @ z_vector
    dWdx = grad_W[:19]
    dWdy = grad_W[19:]
    delta_x_true = (dWdx * Nx_pad) / (2.0 * np.pi)
    delta_y_true = (dWdy * Ny_pad) / (2.0 * np.pi)
    true_centroids = np.zeros_like(ref_centroids)
    true_centroids[:, 0] = ref_centroids[:, 0] + delta_y_true
    true_centroids[:, 1] = ref_centroids[:, 1] + delta_x_true

    # 2. Ejecutar los 3 métodos de pre-seguimiento
    print("=" * 70)
    print(f" EVALUANDO CASO: Modos {args.modes} con Amplitudes {args.amps} lambda")
    despl_medio_gt = np.mean(np.sqrt(delta_x_true**2 + delta_y_true**2))
    despl_max_gt   = np.max(np.sqrt(delta_x_true**2 + delta_y_true**2))
    print(f" Desplazamiento Ground Truth: Medio = {despl_medio_gt:.1f} px | Máximo = {despl_max_gt:.1f} px")
    print("=" * 70)

    # Método 1: Estático (Sin Pre-track)
    c_none = ref_centroids.copy()
    err_none = np.linalg.norm(c_none - true_centroids, axis=1)

    # Método 2: Algoritmo Húngaro
    c_hungarian, candidates, global_tilt = pretrack_vortex_hungarian(If, ref_centroids)
    err_hungarian = np.linalg.norm(c_hungarian - true_centroids, axis=1)

    # Método 3: PatchNet
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    c_patchnet, _ = pretrack_vortex_patchnet(If, ref_centroids, device=device)
    err_patchnet = np.linalg.norm(c_patchnet - true_centroids, axis=1)

    print(f" [Sin Pre-track]:  Error Posicional Medio = {np.mean(err_none):.2f} px | Max = {np.max(err_none):.2f} px")
    print(f" [Alg. Húngaro]:  Error Posicional Medio = {np.mean(err_hungarian):.2f} px | Max = {np.max(err_hungarian):.2f} px")
    print(f" [PatchNet CNN]:  Error Posicional Medio = {np.mean(err_patchnet):.2f} px | Max = {np.max(err_patchnet):.2f} px")
    print("=" * 70)

    # 3. Generar la Figura Comparativa de 3 Paneles
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)
    img_display = np.log1p(If)
    vmin, vmax = np.percentile(img_display, [5, 99.5])

    # Elegir zoom centrado en la región de subaperturas
    yc = np.mean(ref_centroids[:, 0])
    xc = np.mean(ref_centroids[:, 1])
    margin_zoom = 550
    y_lim = [yc - margin_zoom, yc + margin_zoom]
    x_lim = [xc - margin_zoom, xc + margin_zoom]

    roi_half = 64  # Parche 128x128 -> +/- 64 px

    metodos = [
        {"ax": axs[0], "title": "(a) Ventana Estática (Sin Pre-track)\nTruncamiento de ROI por Desborde",
         "centers": c_none, "color": "red", "err": err_none},
        {"ax": axs[1], "title": "(b) Algoritmo Húngaro (Kuhn-Munkres)\nColapso por Invasión Cruzada (Crosstalk)",
         "centers": c_hungarian, "color": "orange", "err": err_hungarian},
        {"ax": axs[2], "title": "(c) Pre-seguimiento Holístico (PatchNet)\nCentrado Dinámico Continuo Óptimo",
         "centers": c_patchnet, "color": "cyan", "err": err_patchnet}
    ]

    for m in metodos:
        ax = m["ax"]
        ax.imshow(img_display, origin='lower', cmap='inferno', vmin=vmin, vmax=vmax)
        centers = m["centers"]

        # Dibujar cajas ROI de 128x128
        for i in range(19):
            y_box = centers[i, 0] - roi_half
            x_box = centers[i, 1] - roi_half
            rect = patches.Rectangle((x_box, y_box), 128, 128, linewidth=1.2, edgecolor=m["color"], facecolor='none', linestyle='--')
            ax.add_patch(rect)
            # Centro estimado
            ax.plot(centers[i, 1], centers[i, 0], 'o', color=m["color"], markersize=4)
            # Punto Ground Truth exacto
            ax.plot(true_centroids[i, 1], true_centroids[i, 0], 'x', color='lime', markersize=6, markeredgewidth=1.5)
            # Etiqueta
            ax.text(centers[i, 1] + 8, centers[i, 0] - 8, f"{i+1}", color='white', fontsize=8, fontweight='bold')

        ax.set_title(m["title"], fontsize=11, fontweight='bold', pad=10)
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.set_xlabel("x [píxeles]", fontsize=10)
        ax.grid(True, alpha=0.2, linestyle=':')

    axs[0].set_ylabel("y [píxeles]", fontsize=10)

    # Leyenda común
    legend_elements = [
        patches.Patch(facecolor='none', edgecolor='red', linestyle='--', label='ROI Estática (128x128 px)'),
        patches.Patch(facecolor='none', edgecolor='orange', linestyle='--', label='ROI Húngaro'),
        patches.Patch(facecolor='none', edgecolor='cyan', linestyle='--', label='ROI Dinámica PatchNet'),
        plt.Line2D([0], [0], marker='x', color='lime', label='Ground Truth Exacto', markersize=7, linestyle='None')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout()
    output_path = os.path.join(base_dir, args.save)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n[ÉXITO] Figura generada y guardada en: {output_path}")


if __name__ == '__main__':
    main()

