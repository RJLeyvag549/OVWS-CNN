"""
scripts/generar_mosaico_campo_fourier_modos_cog.py

Genera 3 figuras panorámicas de alta resolución (1x3 cada una) mostrando el Plano
de Fourier completo del sensor OVWS (l=1) para los 9 modos de Zernike (Z2 a Z10).

Sin flechas superpuestas, para apreciar con máxima claridad la anatomía,
deformación y morfología luminosa de los 19 vórtices ópticos:
  - Parte 1 (1x3): Z2 (Tip X), Z3 (Tilt Y), Z4 (Defocus)
  - Parte 2 (1x3): Z5 (Astig. Obl.), Z6 (Astig. Vert.), Z7 (Coma Horiz.)
  - Parte 3 (1x3): Z8 (Coma Vert.), Z9 (Trefoil Obl.), Z10 (Trefoil Vert.)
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
from functions.zernike_noll import zernike_noll_single_mode


# Amplitudes estructuradas por orden radial
MODES_SPECS = {
    2:  {"name": "Tip (Inclinación X)",      "sym": "Z2",  "order": 1, "amp": 5.00},
    3:  {"name": "Tilt (Inclinación Y)",     "sym": "Z3",  "order": 1, "amp": 5.00},
    4:  {"name": "Defocus (Desenfoque)",     "sym": "Z4",  "order": 2, "amp": 2.50},
    5:  {"name": "Astigmatismo Oblicuo",     "sym": "Z5",  "order": 2, "amp": 2.50},
    6:  {"name": "Astigmatismo Vertical",    "sym": "Z6",  "order": 2, "amp": 2.50},
    7:  {"name": "Coma Horizontal",          "sym": "Z7",  "order": 3, "amp": 1.80},
    8:  {"name": "Coma Vertical",            "sym": "Z8",  "order": 3, "amp": 1.80},
    9:  {"name": "Trefoil Oblicuo",          "sym": "Z9",  "order": 3, "amp": 1.80},
    10: {"name": "Trefoil Vertical",         "sym": "Z10", "order": 3, "amp": 1.80},
}

GRUPOS_1X3 = [
    {"modos": [2, 3, 4],   "archivo": "fourier_planos_1x3_parte1_Z2_Z3_Z4.png",   "titulo": "Plano de Fourier OVWS (l=1) — Inclinaciones (Z2, Z3) y Desenfoque (Z4)"},
    {"modos": [5, 6, 7],   "archivo": "fourier_planos_1x3_parte2_Z5_Z6_Z7.png",   "titulo": "Plano de Fourier OVWS (l=1) — Astigmatismos (Z5, Z6) y Coma H (Z7)"},
    {"modos": [8, 9, 10],  "archivo": "fourier_planos_1x3_parte3_Z8_Z9_Z10.png",  "titulo": "Plano de Fourier OVWS (l=1) — Coma V (Z8) y Trefoils (Z9, Z10)"},
]


def simular_plano_recortado(m, amp, p, X, Y, rho, theta, rmin, rmax, cmin, cmax):
    """Simula y devuelve la imagen de Fourier normalizada y recortada."""
    phase_total, mask_total, _, _ = subaperture_grating_phase(
        X, Y, p['cx_list'], p['cy_list'], p['idx_central'],
        p['R'], p['nx'], p['ny'], p['s'], p['px'], p['py'], p['l']
    )
    Zab = amp * zernike_noll_single_mode(rho, theta, m)
    Zab[rho > 1] = 0
    phase_total[mask_total] += 2.0 * np.pi * Zab[mask_total]
    Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))
    If, _, _ = propagate_fourier_plane(Uin, p['pad_factor'])

    crop_If = If[rmin:rmax, cmin:cmax].copy()
    if crop_If.max() > 0:
        crop_If /= crop_If.max()
    return crop_If


def main():
    print("=" * 82)
    print(" GENERADOR DE PLANOS DE FOURIER EN FORMATO 1x3 DE ALTA RESOLUCIÓN (SIN FLECHAS)")
    print("=" * 82)

    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        print(f"Error: {ref_file} no encontrado.")
        sys.exit(1)

    data = np.load(ref_file)
    p = {
        'ref_centroids': data['ref_centroids'],
        'cx_list': data['cx_list'],
        'cy_list': data['cy_list'],
        'idx_central': int(data['idx_central']),
        'Nsq': int(data['Nsq']),
        'px': float(data['px']), 'py': float(data['py']),
        'nx': float(data['nx']), 'ny': float(data['ny']),
        's': float(data['s']),
        'l': int(data['l']) if 'l' in data else 1,
        'R': int(data['R']),
        'total_w': float(data['total_w']),
        'pad_factor': float(data['pad_factor'])
    }

    Rnorm = p['total_w'] / 2.0
    x = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    y = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Recorte centrado en los 19 spots con buen margen
    margin = 130
    rmin = int(np.min(p['ref_centroids'][:, 0]) - margin)
    rmax = int(np.max(p['ref_centroids'][:, 0]) + margin)
    cmin = int(np.min(p['ref_centroids'][:, 1]) - margin)
    cmax = int(np.max(p['ref_centroids'][:, 1]) + margin)

    ref_local_r = p['ref_centroids'][:, 0] - rmin
    ref_local_c = p['ref_centroids'][:, 1] - cmin

    for g_idx, grupo in enumerate(GRUPOS_1X3):
        print(f"\n[Grupo {g_idx+1}/3] Generando figura 1x3: {grupo['archivo']}...")
        fig, axes = plt.subplots(1, 3, figsize=(21, 7.5))

        for col_idx, m in enumerate(grupo['modos']):
            spec = MODES_SPECS[m]
            amp = spec['amp']
            print(f"  -> Renderizando {spec['sym']}: {spec['name']} ({amp:+.2f}λ)...")

            crop_If = simular_plano_recortado(m, amp, p, X, Y, rho, theta, rmin, rmax, cmin, cmax)

            ax = axes[col_idx]
            ax.imshow(crop_If, cmap='gray', origin='lower')

            # Opcional: Cruces rojas sutiles solo para marcar el origen de reposo
            ax.plot(ref_local_c, ref_local_r, 'r+', markersize=7, mew=1.3, alpha=0.75, label='Centroide Ref (+)' if col_idx == 0 else "")

            # Numeración de subaperturas discreta
            for s_idx in range(len(p['ref_centroids'])):
                ax.text(
                    ref_local_c[s_idx] + 12, ref_local_r[s_idx] + 12,
                    str(s_idx + 1), color='cyan', fontsize=8, fontweight='bold', alpha=0.9
                )

            ax.set_title(
                f"{spec['sym']}: {spec['name']}\nAmplitud = {amp:+.2f}$\\lambda$",
                fontsize=13, fontweight='bold', pad=10
            )
            ax.set_xlabel("Píxeles X (Fourier)", fontsize=11, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel("Píxeles Y (Fourier)", fontsize=11, fontweight='bold')
                ax.legend(loc='upper right', fontsize=9.5, frameon=True)

        plt.suptitle(grupo['titulo'], fontsize=15, fontweight='bold', y=0.98)
        plt.tight_layout()

        out_path = os.path.join(base_dir, grupo['archivo'])
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  [Guardado exitosamente]: {out_path}")

    print("\n" + "=" * 82)
    print(" PROCESO COMPLETADO — 3 FIGURAS PANORÁMICAS 1x3 GENERADAS")
    print("=" * 82)


if __name__ == '__main__':
    main()
