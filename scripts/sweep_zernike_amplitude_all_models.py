"""
scripts/sweep_zernike_amplitude_all_models.py

Barrido de Amplitud Pura de Modos de Zernike (Z2 a Z10) a Tiempo de Exposicion Fijo (1.0 s)
Comparando Centro de Gravedad (CoG) vs Todos los Modelos SpotNet Activos (v15 a v29).

Fisica y Pipeline IDÉNTICOS a scripts/sweep_exposure_all_models.py:
  - Propagacion Fraunhofer exacta con grating y mascara de subaperturas.
  - Reconstruccion modal con zernike_noll_derivatives(cx_list, cy_list, Rnorm) -> A_recon (2*Npup x 10).
  - Evaluacion del RMS sobre rejilla de 200x200 con zernike_noll_basis(rhor, thetar) -> Zgrid (..., 10).
  - CoG y SpotNet idénticos a sweep_exposure_all_models.py con PatchNet pre-tracking.
  - Salidas guardadas en la carpeta 'graficos/'.
"""

import os
import sys
import argparse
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
    zernike_noll_derivatives
)
from functions.rms_phase_error import rms_phase_error
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from inferencia.model_spotnet_5C import SpotNet5C


# ==============================================================================
# PARAMETROS DE CONTROL DE RUIDO CMOS (Configurables directamente aqui)
# ==============================================================================
APPLY_NOISE   = False     # True: Simula ruido CMOS realista | False: Campo optico ANALITICO LIMPIO
PHI_FLUX      = 5.0e8    # Flujo fotonico (fotones/segundo)
T_EXP         = 1.0      # Tiempo de exposicion (segundos)
ETA_QE        = 0.7      # Eficiencia cuantica del detector CMOS
SIGMA_READ    = 30.0     # Ruido de lectura (electrones rms)
N_FWC         = 30000.0  # Full Well Capacity / Limite de saturacion (electrones)
# ==============================================================================

# Configuracion de modos segun orden de Kolmogorov
MODE_CONFIGS = {
    'Z2':  {'noll': 2,  'name': 'Tip (Inclinacion X)',     'min': -4.0, 'max': 4.0, 'step': 0.5},
    'Z3':  {'noll': 3,  'name': 'Tilt (Inclinacion Y)',    'min': -4.0, 'max': 4.0, 'step': 0.5},
    'Z4':  {'noll': 4,  'name': 'Defocus (Desenfoque)',    'min': -3.0, 'max': 3.0, 'step': 0.5},
    'Z5':  {'noll': 5,  'name': 'Astigmatismo Oblicuo',   'min': -2.5, 'max': 2.5, 'step': 0.5},
    'Z6':  {'noll': 6,  'name': 'Astigmatismo Vertical',  'min': -2.5, 'max': 2.5, 'step': 0.5},
    'Z7':  {'noll': 7,  'name': 'Coma Horizontal',        'min': -1.8, 'max': 1.8, 'step': 0.3},
    'Z8':  {'noll': 8,  'name': 'Coma Vertical',          'min': -1.8, 'max': 1.8, 'step': 0.3},
    'Z9':  {'noll': 9,  'name': 'Trefoil Oblicuo',        'min': -1.5, 'max': 1.5, 'step': 0.3},
    'Z10': {'noll': 10, 'name': 'Trefoil Vertical',       'min': -1.5, 'max': 1.5, 'step': 0.3},
}


def find_model_path(model_name):
    p = os.path.join(base_dir, 'inferencia', model_name)
    return p if os.path.exists(p) else None


def run_sweep_for_mode(mode_key, loaded_models, ref_data, device, output_dir, n_iter=4):
    cfg = MODE_CONFIGS[mode_key]
    mode_noll = cfg['noll']
    m_name = cfg['name']

    amps = np.arange(cfg['min'], cfg['max'] + cfg['step'] * 0.5, cfg['step'])
    amps = np.round(amps, 2)
    amps[np.abs(amps) < 1e-6] = 0.0

    print(f"\n{'='*95}")
    print(f"   BARRIDO DE AMPLITUD MODAL: {mode_key} ({m_name})")
    print(f"{'='*95}")
    print(f"  Rango de Amplitudes:    [{cfg['min']:.2f}, +{cfg['max']:.2f}] lambda ({len(amps)} puntos, paso {cfg['step']:.2f} lambda)")
    print(f"  Modo de Ruido CMOS:     {'ACTIVADO (Ruido realista)' if APPLY_NOISE else 'DESACTIVADO (Analitico Limpio Puro)'}")
    if APPLY_NOISE:
        print(f"  Tiempo de Exposicion:   {T_EXP:.2f} s | Flujo: {PHI_FLUX:.1e} fot/s")
        print(f"  Ruido de Lectura:       sigma_read = {SIGMA_READ:.1f} e- | FWC = {int(N_FWC)} e-")
    else:
        print(f"  Condicion:              Campo de Fraunhofer ideal (Sin ruido Poisson ni de lectura)")
    print(f"  Modelos SpotNet:        {', '.join(loaded_models.keys())}")
    print(f"  Iteraciones:            {n_iter if APPLY_NOISE else 1} realizacion(es) por amplitud")
    print(f"{'='*95}\n")

    # Extraer metadatos ópticos (idéntico a sweep_exposure_all_models.py)
    ref_centroids = ref_data['ref_centroids']
    cx_list       = ref_data['cx_list']
    cy_list       = ref_data['cy_list']
    idx_central   = int(ref_data['idx_central'])
    Nsq           = int(ref_data['Nsq'])
    px = float(ref_data['px']); py = float(ref_data['py'])
    nx = float(ref_data['nx']); ny = float(ref_data['ny']); s = float(ref_data['s'])
    l  = int(ref_data['l']) if 'l' in ref_data else 1
    R  = int(ref_data['R'])
    total_w       = float(ref_data['total_w'])
    pad_factor    = float(ref_data['pad_factor'])
    win           = int(ref_data['win'])

    Rnorm = total_w / 2.0

    # Grating base idéntico a sweep_exposure_all_models.py
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Rejilla de evaluacion RMS idéntica a sweep_exposure_all_models.py
    xr = np.linspace(-Rnorm, Rnorm, 200)
    yr = np.linspace(-Rnorm, Rnorm, 200)
    xr_grid, yr_grid = np.meshgrid(xr, yr)
    rhor = np.sqrt(xr_grid**2 + yr_grid**2) / Rnorm
    thetar = np.arctan2(yr_grid, xr_grid)
    mask_pupil_eval = rhor <= 1.0

    Zgrid = zernike_noll_basis(rhor, thetar)  # (200, 200, 10)

    # Matriz de reconstruccion idéntica a sweep_exposure_all_models.py
    A_recon = zernike_noll_derivatives(cx_list, cy_list, Rnorm)  # (2*Npup x 10)

    mean_cog = []
    std_cog  = []
    mean_snet = {k: [] for k in loaded_models.keys()}
    std_snet  = {k: [] for k in loaded_models.keys()}

    print(f"{'Amp (lambda)':<12} | {'RMSE CoG (rad)':<18} | {'Mejor SpotNet':<16} | {'Ganancia vs CoG'}")
    print("-" * 75)

    for amp_val in amps:
        # 1. Sintetizar aberracion modal pura
        Zab = amp_val * zernike_noll_single_mode(rho, theta, mode_noll)
        Zab[rho > 1] = 0.0
        phi_ab = 2.0 * np.pi * Zab

        # Grating de fase con la aberracion inyectada (idéntico a sweep_exposure_all_models.py)
        phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
            X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
        )
        phase_total[mask_total] += phi_ab[mask_total]
        phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
        Uin = mask_total * np.exp(1j * phase_wrapped)

        If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

        # Frente de onda teorico exacto para rms_phase_error
        phi_in = amp_val * Zgrid[..., mode_noll - 1] * (2.0 * np.pi)
        phi_in[~mask_pupil_eval] = np.nan

        cog_iter = []
        snet_iter = {k: [] for k in loaded_models.keys()}

        actual_iter = n_iter if APPLY_NOISE else 1
        for it in range(actual_iter):
            seed_val = int(abs(amp_val * 1000) + it * 7919 + 42)
            np.random.seed(seed_val)
            torch.manual_seed(seed_val)

            if APPLY_NOISE:
                If_noisy = apply_detector_noise(
                    If_clean,
                    Phi=PHI_FLUX,
                    t_exp=T_EXP,
                    eta=ETA_QE,
                    sigma_read=SIGMA_READ,
                    N_FWC=N_FWC
                )
            else:
                If_noisy = If_clean.copy()

            # Pre-tracking comun con PatchNet
            dynamic_centers, _ = pretrack_vortex_patchnet(If_noisy, ref_centroids)

            # 1. Medición CoG
            meas_cog = locate_weighted_centroids(
                If_noisy,
                ax_list=ax_list,
                ay_list=ay_list,
                Nx_pad=Nx_pad,
                Ny_pad=Ny_pad,
                win=win,
                override_centers=dynamic_centers
            )
            delta_cog = meas_cog - ref_centroids
            dWdx_cog = 2.0 * np.pi * delta_cog[:, 1] / Nx_pad
            dWdy_cog = 2.0 * np.pi * delta_cog[:, 0] / Ny_pad
            s_cog = np.concatenate([dWdx_cog, dWdy_cog])
            z_cog_rad, _, _, _ = np.linalg.lstsq(A_recon, s_cog, rcond=None)
            Wrec_cog = np.sum(Zgrid * z_cog_rad.reshape(1, 1, 10), axis=2)
            Wrec_cog[~mask_pupil_eval] = np.nan
            err_cog, _, _ = rms_phase_error(phi_in, Wrec_cog, mask=mask_pupil_eval, remove_piston=True)
            cog_iter.append(float(err_cog))

            # 2. Medición SpotNet para cada modelo
            for m_tag, m_net in loaded_models.items():
                meas_spot = locate_spotnet_centroids(
                    If_noisy,
                    ax_list=ax_list,
                    ay_list=ay_list,
                    Nx_pad=Nx_pad,
                    Ny_pad=Ny_pad,
                    patch_size=128,
                    model=m_net,
                    device=device,
                    override_centers=dynamic_centers
                )
                delta_spot = meas_spot - ref_centroids
                dWdx_spot = 2.0 * np.pi * delta_spot[:, 1] / Nx_pad
                dWdy_spot = 2.0 * np.pi * delta_spot[:, 0] / Ny_pad
                s_spot = np.concatenate([dWdx_spot, dWdy_spot])
                z_spot_rad, _, _, _ = np.linalg.lstsq(A_recon, s_spot, rcond=None)
                Wrec_spot = np.sum(Zgrid * z_spot_rad.reshape(1, 1, 10), axis=2)
                Wrec_spot[~mask_pupil_eval] = np.nan
                err_spot, _, _ = rms_phase_error(phi_in, Wrec_spot, mask=mask_pupil_eval, remove_piston=True)
                snet_iter[m_tag].append(float(err_spot))

        m_c = float(np.mean(cog_iter))
        s_c = float(np.std(cog_iter))
        mean_cog.append(m_c)
        std_cog.append(s_c)

        best_m = None
        best_val = float('inf')
        for k in loaded_models.keys():
            m_s = float(np.mean(snet_iter[k]))
            s_s = float(np.std(snet_iter[k]))
            mean_snet[k].append(m_s)
            std_snet[k].append(s_s)
            if m_s < best_val:
                best_val = m_s
                best_m = k

        gain = ((m_c - best_val) / m_c) * 100.0
        sign_str = "+" if gain >= 0 else ""
        print(f"{amp_val:<12.2f} | {m_c:.4f} ± {s_c:.4f}   | {best_m} ({best_val:.4f})  | {sign_str}{gain:.2f}%")

    print("\n" + "="*115)
    header_models = " | ".join([f"{k:<8}" for k in loaded_models.keys()])
    print(f"{'Amp (lambda)':<12} | {'CoG':<8} | {header_models}")
    print("-" * 115)
    for i, a in enumerate(amps):
        row_str = f"{a:<12.2f} | {mean_cog[i]:<8.4f} | "
        vals = []
        for k in loaded_models.keys():
            val = mean_snet[k][i]
            star = "*" if val < mean_cog[i] else " "
            vals.append(f"{val:.4f}{star:<3}")
        row_str += " | ".join(vals)
        print(row_str)
    print("="*115)
    print("(*) Indica que el modelo supero a CoG.")

    csv_file = os.path.join(output_dir, f"datos_sweep_amplitud_{mode_key}.csv")
    with open(csv_file, 'w', encoding='utf-8') as f:
        cols = ["Amplitud_lambda", "CoG_mean", "CoG_std"]
        for k in loaded_models.keys():
            cols.extend([f"{k}_mean", f"{k}_std"])
        f.write(",".join(cols) + "\n")
        for i, a in enumerate(amps):
            row = [f"{a:.3f}", f"{mean_cog[i]:.6f}", f"{std_cog[i]:.6f}"]
            for k in loaded_models.keys():
                row.extend([f"{mean_snet[k][i]:.6f}", f"{std_snet[k][i]:.6f}"])
            f.write(",".join(row) + "\n")
    print(f"\nDatos CSV guardados en: {csv_file}")

    plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 11})
    fig, ax1 = plt.subplots(figsize=(12, 7), dpi=300)

    ax1.errorbar(
        amps, mean_cog, yerr=std_cog,
        fmt='--D', color='#111111', ecolor='#555555',
        elinewidth=1.2, capsize=4, capthick=1.0,
        linewidth=2.2, markersize=6, alpha=0.9,
        label='CoG (Centro de Gravedad)', zorder=5
    )

    color_map = {
        'v15': '#1F77B4',  # Azul
        'v20': '#2CA02C',  # Verde
        'v21': '#17BECF',  # Cian
        'v23': '#8C564B',  # Marron / Cafe
        'v24': '#FF7F0E',  # Naranja
        'v25': '#9467BD',  # Purpura
        'v28': '#E377C2',  # Magenta
        'v29': '#7F7F7F',  # Gris medio
        'v30': '#00CC96',  # Verde Menta Brillante (Modelo v30 Definitivo)
        'v31': '#D62728',  # Rojo Intenso (From Scratch)
        'v32': '#FFD700',  # Amarillo Oro Brillante (Especialista Modos Puros)
    }
    marker_map = {
        'v15': 'o', 'v20': 's', 'v21': '^', 'v23': 'v',
        'v24': 'P', 'v25': 'X', 'v28': 'h', 'v29': 'd', 'v30': '*', 'v31': 'H', 'v32': 'p'
    }

    for k in loaded_models.keys():
        c = color_map.get(k, '#7F7F7F')
        m = marker_map.get(k, 'o')
        lw = 2.4 if k in ['v28', 'v29'] else 1.6
        ms = 6 if k in ['v28', 'v29'] else 5
        ax1.errorbar(
            amps, mean_snet[k], yerr=std_snet[k],
            fmt=f'-{m}', color=c, ecolor=c,
            elinewidth=1.0, capsize=3, capthick=0.8,
            linewidth=lw, markersize=ms, alpha=0.9,
            label=f'SpotNet {k}', zorder=4
        )

    ax1.set_xlabel(f'Amplitud del Modo {mode_key} puro ($\\lambda$)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('RMSE de Fase (rad)', fontsize=12, fontweight='bold', color='black')
    ax1.set_title(
        f'Barrido de Amplitud Modal: {mode_key} ({m_name})\n'
        f'CoG vs Modelos SpotNet (t_exp = 1.0 s fijo, $\\Phi = 5.0\\times 10^8$ fot/s, CMOS calibrado)',
        fontsize=13, fontweight='bold', pad=14
    )
    ax1.grid(True, which='both', linestyle='--', linewidth=0.6, alpha=0.6)
    ax1.axvline(0.0, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)

    ax2 = ax1.twinx()
    y1, y2 = ax1.get_ylim()
    ax2.set_ylim(y1 / (2.0 * np.pi), y2 / (2.0 * np.pi))
    ax2.set_ylabel('RMSE de Fase (ondas $\\lambda$)', fontsize=12, fontweight='bold', color='#444444')

    ax1.legend(loc='upper right', frameon=True, framealpha=0.92, facecolor='white', edgecolor='#cccccc', fontsize=9.5)
    fig.tight_layout()

    png_file = os.path.join(output_dir, f"grafico_sweep_amplitud_{mode_key}.png")
    fig.savefig(png_file, dpi=300)
    plt.close(fig)
    print(f"Grafico guardado en: {png_file}\n")


def main():
    parser = argparse.ArgumentParser(description="Barrido de amplitud por modo de Zernike a t_exp=1.0 s fijo")
    parser.add_argument('--mode', type=str, default='Z4', choices=list(MODE_CONFIGS.keys()),
                        help="Modo a barrer (Z2..Z10). Default Z4.")
    parser.add_argument('--all', action='store_true',
                        help="Barrer secuencialmente TODOS los modos Z2 a Z10.")
    parser.add_argument('--iter', type=int, default=4,
                        help="Iteraciones estocasticas de ruido por amplitud (default 4).")
    args = parser.parse_args()

    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"No se encontro {ref_file}")
    ref_data = np.load(ref_file)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDispositivo activo: {device}")

    output_dir = os.path.join(base_dir, 'graficos')
    os.makedirs(output_dir, exist_ok=True)

    loaded_models = {}
    print("\nCargando modelos SpotNet en memoria GPU...")
    for v in range(14, 33):
        m_name = f"spotnet_model_v{v}.pth"
        m_path = find_model_path(m_name)
        if m_path:
            try:
                m_obj = SpotNet5C(patch_size=128).to(device)
                m_obj.load_state_dict(torch.load(m_path, map_location=device))
                m_obj.eval()
                loaded_models[f"v{v}"] = m_obj
                print(f"  [OK] SpotNet v{v:<2} cargado desde: {os.path.basename(m_path)}")
            except Exception as e:
                print(f"  [ERR] No se pudo cargar {m_name}: {e}")

    if not loaded_models:
        print("Error: No se encontro ningun modelo en inferencia/.")
        return

    modes_to_run = list(MODE_CONFIGS.keys()) if args.all else [args.mode]

    for m in modes_to_run:
        run_sweep_for_mode(m, loaded_models, ref_data, device, output_dir, n_iter=args.iter)

    print("\nBarrido modal completado con exito!")
    print(f"Todos los archivos generados estan en: '{output_dir}'")


if __name__ == '__main__':
    main()
