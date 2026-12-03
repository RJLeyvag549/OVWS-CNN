"""
scripts/generar_figura_introduccion_kolmogorov_5_5.py

Genera la Figura 5.5a (Visual e Introductoria) en formato 2x2:
Muestra la evolución de la morfología del frente de onda de Kolmogorov en la pupila:
  (a) Frente de Onda Plano / Referencia (D/r0 = 0.0)
  (b) Turbulencia Débil (D/r0 = 1.0)
  (c) Turbulencia Moderada (D/r0 = 3.0)
  (d) Turbulencia Severa (D/r0 = 6.0)
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_basis
)

NOLL_COEFFICIENTS = np.array([
    0.0, 0.448, 0.448, 0.0232, 0.0232, 0.0232, 0.00619, 0.00619, 0.00619, 0.00619
], dtype=np.float64)


def main():
    print("=" * 82)
    print(" GENERANDO FIGURA 5.5a: MAPAS 2x2 DE FRENTE DE ONDA KOLMOGOROV")
    print("=" * 82)

    ref_file = os.path.join(base_dir, 'ref_data.npz')
    data = np.load(ref_file)
    total_w = float(data['total_w'])
    Rnorm = total_w / 2.0

    # Rejilla de alta resolución para mapas de fase suaves (256x256)
    Neval = 256
    xr = np.linspace(-Rnorm, Rnorm, Neval)
    yr = np.linspace(-Rnorm, Rnorm, Neval)
    Xr, Yr = np.meshgrid(xr, yr)
    rhor = np.sqrt(Xr**2 + Yr**2) / Rnorm
    thetar = np.arctan2(Yr, Xr)
    mask = (rhor <= 1.0)

    Zgrid = zernike_noll_basis(rhor, thetar)

    casos = [
        {"titulo": "(a) Frente de Onda Plano (Referencia)", "dr0": 0.0, "sub": "Sin turbulencia"},
        {"titulo": "(b) Turbulencia Débil",                 "dr0": 1.0, "sub": r"Seeing excelente ($D/r_0 = 1.0$)"},
        {"titulo": "(c) Turbulencia Moderada",              "dr0": 3.0, "sub": r"Condiciones estándar ($D/r_0 = 3.0$)"},
        {"titulo": "(d) Turbulencia Severa",                "dr0": 6.0, "sub": r"Seeing degradado ($D/r_0 = 6.0$)"},
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.5))
    axes = axes.flatten()

    for idx, c in enumerate(casos):
        ax = axes[idx]
        d_val = c["dr0"]

        if d_val == 0.0:
            phi_map = np.zeros_like(rhor)
            phi_map[~mask] = np.nan
            w_rms_val = 0.0
        else:
            # Generar realizaciones consistentes usando semilla fija
            sigma_modes = np.sqrt(NOLL_COEFFICIENTS) * (d_val ** (5.0 / 6.0))
            rng = np.random.default_rng(2026 + int(d_val * 10))
            z_amps = np.zeros(10)
            for m in range(1, 10):
                z_amps[m] = rng.normal(0.0, sigma_modes[m])

            # Sintetizar fase 2D
            phi_map = np.zeros_like(rhor)
            for m in range(1, 10):
                phi_map += z_amps[m] * Zgrid[..., m]
            phi_map *= 2.0 * np.pi
            # Remover pistón sobre la pupila válida
            phi_valid = phi_map[mask]
            phi_map[mask] = phi_valid - np.mean(phi_valid)
            w_rms_val = np.sqrt(np.mean(phi_map[mask]**2))
            phi_map[~mask] = np.nan

        im = ax.imshow(phi_map, cmap='jet', origin='lower')
        ax.set_title(f"{c['titulo']}\n{c['sub']} | $W_{{\\mathrm{{RMS}}}} = {w_rms_val:.2f}\\,\\mathrm{{rad}}$",
                     fontsize=11.5, fontweight='bold', pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Fase $\\phi(x,y)$ [rad]", fontsize=10, fontweight='bold')

    plt.tight_layout()
    out_file = os.path.join(base_dir, "figura_5_5_introduccion_kolmogorov.png")
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[Guardado]: {out_file}")


if __name__ == '__main__':
    main()
