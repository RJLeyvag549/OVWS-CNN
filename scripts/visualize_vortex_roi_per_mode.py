"""
scripts/visualize_vortex_roi_per_mode.py

Visualiza y analiza el impacto directo de CADA MODO DE ZERNIKE individual (o combinación personalizada)
sobre la geometría del vórtice óptico en su ROI (Patch de 128x128 px y ventana CoG), SIN RUIDO.

Permite:
  1. Ver qué le hace cada Zernike al anillo del vórtice (deformación de intensidad, astigmatismo, coma, trefoil).
  2. Tener una sección clara y editable para cambiar las amplitudes y modos manualmente con listas/vectores.
  3. Visualizar la subapertura central (#10) y/o subaperturas periféricas (ej. #2, #5, #8) donde el gradiente es máximo.
  4. Comparar el vórtice de referencia (ideal) vs el vórtice aberrado.
  5. Inspeccionar el perfil de intensidad 1D (corte transversal) y mapa de contornos 2D.

Uso:
  python scripts/visualize_vortex_roi_per_mode.py
  python scripts/visualize_vortex_roi_per_mode.py --subap 10
  python scripts/visualize_vortex_roi_per_mode.py --mode 8 --amp 1.5
  python scripts/visualize_vortex_roi_per_mode.py --save_plots
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_radial_orders
)


# ==============================================================================
# SECCIÓN CONFIGURABLE POR EL USUARIO: MODOS Y AMPLITUDES (EN ONDAS LAMBDA)
# ==============================================================================
# Puedes editar directamente estos diccionarios/listas para tus pruebas:
# Por defecto se definen las amplitudes por orden físico (Kolmogorov) usadas en el benchmark:
MODES_CONFIG = {
    2:  {"name": "Tip (Inclinación X)",      "symbol": "Z2",  "order": 1, "default_amp": 2.00},
    3:  {"name": "Tilt (Inclinación Y)",     "symbol": "Z3",  "order": 1, "default_amp": 2.00},
    4:  {"name": "Defocus (Desenfoque)",     "symbol": "Z4",  "order": 2, "default_amp": 1.20},
    5:  {"name": "Astigmatismo Oblicuo",     "symbol": "Z5",  "order": 2, "default_amp": 1.00},
    6:  {"name": "Astigmatismo Vertical",    "symbol": "Z6",  "order": 2, "default_amp": 1.00},
    7:  {"name": "Coma Horizontal",          "symbol": "Z7",  "order": 3, "default_amp": 0.65},
    8:  {"name": "Coma Vertical",            "symbol": "Z8",  "order": 3, "default_amp": 0.65},
    9:  {"name": "Trefoil Oblicuo",          "symbol": "Z9",  "order": 3, "default_amp": 0.45},
    10: {"name": "Trefoil Vertical",         "symbol": "Z10", "order": 3, "default_amp": 0.45},
}

# Si deseas evaluar un conjunto combinado o personalizado directo en código:
CUSTOM_MODES_LIST = [2, 4, 8]        # Modos Noll deseados
CUSTOM_AMPS_LIST  = [1.0, 1.0, 0.5]  # Amplitudes en lambda asociadas


def simulate_pure_mode_roi(mode_noll, amp_lambda, subap_idx=10, patch_size=128, win_cog=16):
    """
    Simula el campo óptico limpio para un modo de Zernike puro y extrae el ROI
    de la subapertura indicada (1 a 19), junto con el ROI de referencia sin aberración.
    """
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"No se encontró {ref_file}")

    ref_data = np.load(ref_file)
    ref_centroids = ref_data['ref_centroids']
    cx_list       = ref_data['cx_list']
    cy_list       = ref_data['cy_list']
    Nsq           = int(ref_data['Nsq'])
    px            = float(ref_data['px'])
    py            = float(ref_data['py'])
    nx            = float(ref_data['nx'])
    ny            = float(ref_data['ny'])
    s             = float(ref_data['s'])
    l             = int(ref_data['l']) if 'l' in ref_data else 1
    R             = int(ref_data['R'])
    total_w       = float(ref_data['total_w'])
    pad_factor    = float(ref_data['pad_factor'])
    Rnorm         = total_w / 2.0

    # Grid pupilar
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # 1. Fase instrumental ideal de la máscara de subaperturas
    phase_total, mask_total = subaperture_grating_phase(
        X, Y, cx_list, cy_list, px, py, nx, ny, s, l, R, total_w
    )

    # 2. Generar caso de REFERENCIA (Limpio y sin aberración)
    phase_wrapped_ref = np.mod(phase_total, 2.0 * np.pi)
    Uin_ref = mask_total * np.exp(1j * phase_wrapped_ref)
    If_ref, Nx_pad, Ny_pad = propagate_fourier_plane(Uin_ref, pad_factor)

    # 3. Inyectar modo puro de Zernike
    Zab = np.zeros(rho.shape, dtype=float)
    if mode_noll is not None and amp_lambda != 0:
        Zab = amp_lambda * zernike_noll_single_mode(rho, theta, mode_noll)
        Zab[rho > 1] = 0

    phase_ab = phase_total.copy()
    phase_ab[mask_total] += 2.0 * np.pi * Zab[mask_total]
    phase_wrapped_ab = np.mod(phase_ab, 2.0 * np.pi)
    Uin_ab = mask_total * np.exp(1j * phase_wrapped_ab)

    # Propagar al plano de Fourier SIN RUIDO
    If_ab, _, _ = propagate_fourier_plane(Uin_ab, pad_factor)

    # 4. Extraer el parche ROI para la subapertura elegida (índice 0 a 18)
    subap_i = subap_idx - 1
    ref_r, ref_c = ref_centroids[subap_i]

    # Centro dinámico estimado por CoG en la ventana win_cog
    cog_meas = locate_weighted_centroids(
        If_ab, [cx_list[subap_i]], [cy_list[subap_i]],
        Nx_pad, Ny_pad, win_cog,
        override_centers=np.array([[ref_r, ref_c]])
    )
    meas_r, meas_c = cog_meas[0]

    # Recorte ROI de patch_size x patch_size alrededor del centro de referencia
    half_p = patch_size // 2
    r0 = int(round(ref_r)) - half_p
    r1 = r0 + patch_size
    c0 = int(round(ref_c)) - half_p
    c1 = c0 + patch_size

    # Parche recortado
    roi_ref = If_ref[r0:r1, c0:c1].copy()
    roi_ab  = If_ab[r0:r1, c0:c1].copy()

    # Normalización al pico [0, 1]
    if roi_ref.max() > 0: roi_ref /= roi_ref.max()
    if roi_ab.max() > 0:  roi_ab  /= roi_ab.max()

    # Coordenadas relativas dentro del parche
    ref_in_patch  = [ref_r - r0, ref_c - c0]
    meas_in_patch = [meas_r - r0, meas_c - c0]

    return {
        "roi_ref": roi_ref,
        "roi_ab": roi_ab,
        "ref_pos": ref_in_patch,
        "cog_pos": meas_in_patch,
        "shift_vector": [meas_r - ref_r, meas_c - ref_c],
        "shift_mag": np.sqrt((meas_r - ref_r)**2 + (meas_c - ref_c)**2),
        "patch_limits": (r0, r1, c0, c1),
        "mode_noll": mode_noll,
        "amp_lambda": amp_lambda,
        "subap_idx": subap_idx
    }


def plot_single_mode_detail(sim_data, save_path=None):
    """
    Muestra un análisis detallado 2D y 1D del parche ROI para un modo específico.
    """
    mode = sim_data["mode_noll"]
    amp = sim_data["amp_lambda"]
    subap = sim_data["subap_idx"]
    roi_ref = sim_data["roi_ref"]
    roi_ab = sim_data["roi_ab"]
    ref_pos = sim_data["ref_pos"]
    cog_pos = sim_data["cog_pos"]
    shift_mag = sim_data["shift_mag"]
    dy, dx = sim_data["shift_vector"]

    info = MODES_CONFIG.get(mode, {"name": f"Modo Z{mode}", "symbol": f"Z{mode}"})

    fig = plt.figure(figsize=(15, 5.5))

    # 1. ROI Referencia
    ax1 = fig.add_subplot(1, 3, 1)
    im1 = ax1.imshow(roi_ref, cmap='inferno', origin='lower')
    ax1.plot(ref_pos[1], ref_pos[0], 'c+', markersize=12, mew=2, label='Centro Referencia')
    circ = Circle((ref_pos[1], ref_pos[0]), 16, color='cyan', fill=False, linestyle='--', linewidth=1.2, label='Ventana CoG (r=16)')
    ax1.add_patch(circ)
    ax1.set_title(f"SubAp #{subap} — Referencia Limpia (Sin Aberración)\nVórtice Circular Simétrico", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Píxeles X (en ROI)")
    ax1.set_ylabel("Píxeles Y (en ROI)")
    ax1.legend(loc='upper right', fontsize=8)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # 2. ROI Aberrado
    ax2 = fig.add_subplot(1, 3, 2)
    im2 = ax2.imshow(roi_ab, cmap='inferno', origin='lower')
    ax2.plot(ref_pos[1], ref_pos[0], 'c+', markersize=12, mew=2, label='Centro Referencia')
    ax2.plot(cog_pos[1], cog_pos[0], 'go', markersize=7, label=f'CoG Medido (Δs={shift_mag:.2f} px)')
    ax2.annotate(
        "", xy=(cog_pos[1], cog_pos[0]), xytext=(ref_pos[1], ref_pos[0]),
        arrowprops=dict(arrowstyle="->", color="lime", lw=1.8)
    )
    ax2.set_title(
        f"Aberración: {info['symbol']} ({info['name']})\nAmplitud = {amp:+.2f} $\\lambda$ | $\\Delta y={dy:+.2f}, \\Delta x={dx:+.2f}$ px",
        fontsize=11, fontweight='bold', color='navy'
    )
    ax2.set_xlabel("Píxeles X (en ROI)")
    ax2.set_ylabel("Píxeles Y (en ROI)")
    ax2.legend(loc='upper right', fontsize=8)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # 3. Perfil de Intensidad 1D (Corte Transversal Horizontal a través del centro)
    ax3 = fig.add_subplot(1, 3, 3)
    cy_ref = int(round(ref_pos[0]))
    cy_ab = int(round(cog_pos[0]))
    
    perfil_ref = roi_ref[cy_ref, :]
    perfil_ab = roi_ab[cy_ab, :]
    x_axis = np.arange(len(perfil_ref)) - ref_pos[1]

    ax3.plot(x_axis, perfil_ref, 'c--', lw=2.0, label='Referencia (Corte Y_ref)')
    ax3.plot(x_axis, perfil_ab, 'r-', lw=2.2, label=f'{info["symbol"]} (Corte Y_cog)')
    ax3.axvline(0, color='cyan', linestyle=':', alpha=0.7, label='Eje X Referencia')
    ax3.axvline(cog_pos[1] - ref_pos[1], color='lime', linestyle=':', alpha=0.8, label='Centro CoG')
    
    ax3.set_title("Corte Transversal 1D de Intensidad\n(Morfología y Asimetría del Vórtice)", fontsize=11, fontweight='bold')
    ax3.set_xlabel("Desplazamiento horizontal relativo al centro (px)")
    ax3.set_ylabel("Intensidad Normalizada")
    ax3.grid(True, linestyle=':', alpha=0.6)
    ax3.set_ylim(-0.05, 1.05)
    ax3.legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"[Gráfico guardado]: {save_path}")
    plt.show()


def plot_mosaic_all_modes(subap_idx=10, amps_dict=None, save_path=None):
    """
    Genera un mosaico 3x3 comparando los 9 modos de Zernike (Z2 a Z10)
    en la misma subapertura para observar directamente el efecto de cada aberración.
    """
    if amps_dict is None:
        amps_dict = {m: MODES_CONFIG[m]["default_amp"] for m in MODES_CONFIG.keys()}

    modes = list(range(2, 11))
    fig, axes = plt.subplots(3, 3, figsize=(13, 13))
    axes = axes.flatten()

    print(f"\n[Mosaico ROI 128x128] Generando campo para SubAp #{subap_idx} con amplitudes de Zernike:")
    for idx, m in enumerate(modes):
        amp = amps_dict.get(m, 1.0)
        info = MODES_CONFIG[m]
        print(f"  -> {info['symbol']} ({info['name']:<24}): Amp = {amp:+.2f} lambda")

        sim = simulate_pure_mode_roi(mode_noll=m, amp_lambda=amp, subap_idx=subap_idx)
        ax = axes[idx]
        im = ax.imshow(sim["roi_ab"], cmap='inferno', origin='lower')
        
        # Marcadores
        r_pos = sim["ref_pos"]
        c_pos = sim["cog_pos"]
        ax.plot(r_pos[1], r_pos[0], 'c+', markersize=9, mew=1.5)
        ax.plot(c_pos[1], c_pos[0], 'go', markersize=5)
        ax.annotate(
            "", xy=(c_pos[1], c_pos[0]), xytext=(r_pos[1], r_pos[0]),
            arrowprops=dict(arrowstyle="->", color="lime", lw=1.5)
        )

        ax.set_title(
            f"{info['symbol']} ({info['name']})\nAmp={amp:+.2f}$\\lambda$ | $\\Delta={sim['shift_mag']:.2f}$ px",
            fontsize=9.5, fontweight='bold'
        )
        ax.set_xticks([]); ax.set_yticks([])

    plt.suptitle(
        f"Impacto de Cada Modo de Zernike en el ROI del Vórtice (SubAp #{subap_idx}, Sin Ruido)\n"
        f"[Cruz Cyan: Centro Ref | Círculo Verde: CoG | Flecha Verde: Vector de Desplazamiento]",
        fontsize=13, fontweight='bold', y=0.99
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"\n[Mosaico guardado]: {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualiza el impacto de los modos de Zernike en el ROI del vórtice sin ruido.")
    parser.add_argument('--mode', type=int, default=None, help="Modo Noll a visualizar (2 a 10). Si no se pasa, muestra el mosaico completo.")
    parser.add_argument('--amp', type=float, default=None, help="Amplitud en lambda para el modo seleccionado.")
    parser.add_argument('--subap', type=int, default=10, help="Número de Subapertura a inspeccionar (1 a 19, default 10: central).")
    parser.add_argument('--save_plots', action='store_true', help="Guarda los gráficos generados en disco.")
    args = parser.parse_args()

    # Si el usuario eligió un modo específico por CLI
    if args.mode is not None:
        m = args.mode
        amp = args.amp if args.amp is not None else MODES_CONFIG.get(m, {}).get("default_amp", 1.0)
        print(f"\nSimulando ROI para Modo Noll Z{m} ({MODES_CONFIG.get(m, {}).get('name', 'Personalizado')}) | Amp = {amp} lambda | SubAp #{args.subap}")
        sim = simulate_pure_mode_roi(mode_noll=m, amp_lambda=amp, subap_idx=args.subap)
        save_path = f"roi_vortex_Z{m}_subap{args.subap}.png" if args.save_plots else None
        plot_single_mode_detail(sim, save_path=save_path)
    else:
        # Mosaico de todos los modos con las amplitudes configuradas
        save_path = f"mosaico_vortex_roi_subap{args.subap}.png" if args.save_plots else None
        plot_mosaic_all_modes(subap_idx=args.subap, save_path=save_path)


if __name__ == '__main__':
    main()

