"""
scripts/generar_figura_planos_ruido_cmos_5_4.py

Genera la Figura Visual 5.4 para el inicio de la Sección 5.4 de la Tesis:
"Inspección Visual del Plano de Fourier bajo distintos Regímenes de Ruido CMOS".

Muestra el patrón completo del sensor OVWS (l=1, 19 subaperturas) sin aberración:
  1. Analítico Limpio (Sin ruido, sigma=0).
  2. Nominal de Laboratorio (t_exp = 1.0s, Phi = 5e8 fot/s, sigma_read = 30 e-).
  3. Fotocongelado Crítico (t_exp = 0.05s, Phi = 2e7 fot/s, sigma_read = 30 e-).

Incluye un recuadro de aumento (zoom) al vórtice central (#10) para apreciar
la degradación morfológica a escala de píxel.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.apply_detector_noise import apply_detector_noise


def main():
    print("=" * 82)
    print(" GENERADOR DE FIGURA VISUAL 5.4: PLANOS DE FOURIER CON RUIDO CMOS")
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

    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    # 1. Simular campo de referencia limpio en pupila (sin aberración)
    phase_total, mask_total, _, _ = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )
    Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))
    If_ideal, _, _ = propagate_fourier_plane(Uin, pad_factor)

    # 2. Definición de los 4 regímenes radiométricos oficiales (Flujo calibrado Phi = 5e8 fot/s)
    regimenes = [
        {
            "titulo": "(a) Analítico Limpio",
            "subtitulo": "Sin ruido ($\\sigma = 0$)",
            "cfg": None
        },
        {
            "titulo": "(b) Fotocongelado Crítico",
            "subtitulo": "$t_{\\mathrm{exp}} = 0.10\\,\\mathrm{s},\\ \\Phi = 5\\times 10^8\\,\\mathrm{fot/s},\\ \\sigma_{\\mathrm{read}} = 30\\,e^-$",
            "cfg": {"Phi": 5e8, "t_exp": 0.1, "eta": 0.7, "sigma_read": 30.0, "N_FWC": 30000.0}
        },
        {
            "titulo": "(c) Nominal Laboratorio",
            "subtitulo": "$t_{\\mathrm{exp}} = 1.00\\,\\mathrm{s},\\ \\Phi = 5\\times 10^8\\,\\mathrm{fot/s},\\ \\sigma_{\\mathrm{read}} = 30\\,e^-$",
            "cfg": {"Phi": 5e8, "t_exp": 1.00, "eta": 0.7, "sigma_read": 30.0, "N_FWC": 30000.0}
        },
        {
            "titulo": "(d) Alta Exposición",
            "subtitulo": "$t_{\\mathrm{exp}} = 5.00\\,\\mathrm{s},\\ \\Phi = 5\\times 10^8\\,\\mathrm{fot/s},\\ \\sigma_{\\mathrm{read}} = 30\\,e^-$",
            "cfg": {"Phi": 5e8, "t_exp": 5.00, "eta": 0.7, "sigma_read": 30.0, "N_FWC": 30000.0}
        }
    ]

    # Recorte centrado en las 19 subaperturas
    margin = 130
    rmin = int(np.min(ref_centroids[:, 0]) - margin)
    rmax = int(np.max(ref_centroids[:, 0]) + margin)
    cmin = int(np.min(ref_centroids[:, 1]) - margin)
    cmax = int(np.max(ref_centroids[:, 1]) + margin)

    # Coordenadas locales del centroide central (#10, subap_idx 9) para el zoom inset
    central_r_local = int(round(ref_centroids[9, 0] - rmin))
    central_c_local = int(round(ref_centroids[9, 1] - cmin))
    zoom_radius = 28

    # Formato de cuadrícula 2x2 ideal para página de tesis
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.flatten()

    for idx, reg in enumerate(regimenes):
        print(f"  [{idx+1}/4] Generando plano para {reg['titulo']}...")

        if reg["cfg"] is None:
            # Caso limpio
            img = If_ideal.copy()
        else:
            # Caso con ruido CMOS
            np.random.seed(42)  # Semilla fija para reproducibilidad visual perfecta
            img = apply_detector_noise(
                If_ideal.copy(),
                Phi=reg["cfg"]["Phi"],
                t_exp=reg["cfg"]["t_exp"],
                eta=reg["cfg"]["eta"],
                sigma_read=reg["cfg"]["sigma_read"],
                N_FWC=reg["cfg"]["N_FWC"]
            )

        crop = img[rmin:rmax, cmin:cmax].copy()
        # Escala logarítmica para revelar el ruido de fondo y textura de los vórtices
        crop_disp = np.log(1.0 + np.maximum(crop, 0.0))
        if crop_disp.max() > crop_disp.min():
            crop_disp = (crop_disp - crop_disp.min()) / (crop_disp.max() - crop_disp.min())

        ax = axes[idx]
        im = ax.imshow(crop_disp, cmap='gray', origin='lower')
        ax.set_title(f"{reg['titulo']}\n{reg['subtitulo']}", fontsize=12.0, fontweight='bold', pad=12)
        ax.set_xticks([])
        ax.set_yticks([])

        # Inset zoom al vórtice central (#10)
        ax_ins = inset_axes(ax, width="32%", height="32%", loc="lower right", borderpad=1.2)
        r0_z = max(0, central_r_local - zoom_radius)
        r1_z = min(crop_disp.shape[0], central_r_local + zoom_radius)
        c0_z = max(0, central_c_local - zoom_radius)
        c1_z = min(crop_disp.shape[1], central_c_local + zoom_radius)
        zoom_patch = crop_disp[r0_z:r1_z, c0_z:c1_z]

        ax_ins.imshow(zoom_patch, cmap='gray', origin='lower')
        ax_ins.set_xticks([])
        ax_ins.set_yticks([])
        ax_ins.set_title("Detalle SubAp #10", fontsize=8.5, color='yellow', fontweight='bold', pad=2)
        for spine in ax_ins.spines.values():
            spine.set_edgecolor('yellow')
            spine.set_linewidth(1.8)

    plt.tight_layout()

    out_file = os.path.join(base_dir, "figura_5_4_planos_ruido_cmos_comparativa.png")
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[ÉXITO] Figura generada y guardada en: {out_file}")


if __name__ == '__main__':
    main()

