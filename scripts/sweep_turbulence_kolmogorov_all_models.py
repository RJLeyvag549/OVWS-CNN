"""
scripts/sweep_turbulence_kolmogorov_all_models.py

Barrido de Fuerza de Turbulencia Atmosferica Kolmogorov Multimodal (D/r0)
Comparando Centro de Gravedad (CoG) vs el Grupo de Elite SpotNet Activo (v15, v23, v24, v25, v28, v29).

Fisica de Kolmogorov:
  - Activacion simultanea de los 9 modos de Zernike (Z2 a Z10).
  - Varianza por modo dada por Noll (1976): sigma_j^2 = C_j * (D / r0)^(5/3).
  - Coeficientes de Noll exactos para Z2..Z10:
      * Z2, Z3 (Tip/Tilt, n=1):        C_j = 0.448
      * Z4..Z6 (Defocus, Astig, n=2):   C_j = 0.0232
      * Z7..Z10 (Coma, Trefoil, n=3):   C_j = 0.00619
  - Barrido de severidad de turbulencia: D/r0 in [1.0, 15.0]
      * D/r0 = 1 to 3:   Turbulencia debil (seeing excelente)
      * D/r0 = 4 to 8:   Turbulencia moderada tipica en observatorios
      * D/r0 = 9 to 15:  Turbulencia severa / extrema
  - Tiempo de exposicion fijo: t_exp = 1.0 s | Phi = 5.0e8 fot/s | Ruido CMOS calibrado.
  - Multiples realizaciones estocasticas de atmosfera (iteraciones = 5) con barras de error.
  - Salidas guardadas en 'graficos/':
      * 'graficos/grafico_sweep_turbulencia_kolmogorov.png'
      * 'graficos/datos_sweep_turbulencia_kolmogorov.csv'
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


# Coeficientes analiticos de varianza modal de Noll (1976) para modos Noll 1..10 (1-indexed)
# Modo 1 (Piston) = 0.0 (no medible)
NOLL_COEFFICIENTS = np.array([
    0.0,      # Z1 (Piston)
    0.448,    # Z2 (Tip)
    0.448,    # Z3 (Tilt)
    0.0232,   # Z4 (Defocus)
    0.0232,   # Z5 (Astigmatismo oblicuo)
    0.0232,   # Z6 (Astigmatismo vertical)
    0.00619,  # Z7 (Coma horizontal)
    0.00619,  # Z8 (Coma vertical)
    0.00619,  # Z9 (Trefoil oblicuo)
    0.00619   # Z10 (Trefoil vertical)
], dtype=np.float64)


def find_model_path(model_name):
    p = os.path.join(base_dir, 'inferencia', model_name)
    return p if os.path.exists(p) else None


def main():
    parser = argparse.ArgumentParser(description="Barrido de Turbulencia Kolmogorov Multimodal (D/r0)")
    parser.add_argument('--iter', type=int, default=5,
                        help="Numero de realizaciones atmosfericas estocasticas por valor de D/r0 (default 5).")
    args = parser.parse_args()

    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"No se encontro {ref_file}")
    ref_data = np.load(ref_file)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDispositivo activo: {device}")

    output_dir = os.path.join(base_dir, 'graficos')
    os.makedirs(output_dir, exist_ok=True)

    # Cargar los modelos activos de inferencia/
    loaded_models = {}
    print("\nCargando modelos del Grupo de Elite SpotNet en memoria GPU...")
    for v in [15, 23, 24, 25, 28, 29, 30, 31]:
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

    # Extraer metadatos opticos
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

    # Grating base
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Rejilla de evaluacion RMS analitica de 200x200
    xr = np.linspace(-Rnorm, Rnorm, 200)
    yr = np.linspace(-Rnorm, Rnorm, 200)
    xr_grid, yr_grid = np.meshgrid(xr, yr)
    rhor = np.sqrt(xr_grid**2 + yr_grid**2) / Rnorm
    thetar = np.arctan2(yr_grid, xr_grid)
    mask_pupil_eval = rhor <= 1.0

    Zgrid = zernike_noll_basis(rhor, thetar)  # (200, 200, 10)
    A_recon = zernike_noll_derivatives(cx_list, cy_list, Rnorm)  # (2*Npup x 10)

    # Precomputar bases Zernike en rejilla completa (Nsq x Nsq) para sintesis rapida
    Z_full = np.zeros((10, Nsq, Nsq), dtype=np.float64)
    for m in range(2, 11):
        zb = zernike_noll_single_mode(rho, theta, m)
        zb[rho > 1.0] = 0.0
        Z_full[m - 1] = zb

    # Valores de fuerza de turbulencia D/r0 a barrer
    d_over_r0_list = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0]

    print(f"\n{'='*98}")
    print(f"   BARRIDO DE TURBULENCIA KOLMOGOROV MULTIMODAL (D/r0)")
    print(f"{'='*98}")
    print(f"  Modos Activos Simultaneos:  9 modos de Zernike (Z2 a Z10)")
    print(f"  Valores de D/r0 evaluados:  {d_over_r0_list}")
    print(f"  Tiempo de Exposicion:       1.0 s fijo (Optimo de fotorrecepcion)")
    print(f"  Flujo Fotonico (Phi):       5.0e+08 fot/s | Ruido CMOS calibrado (sigma=30 e-)")
    print(f"  Modelos SpotNet:            {', '.join(loaded_models.keys())}")
    print(f"  Realizaciones atmosfericas: {args.iter} muestras estocasticas independientes por D/r0")
    print(f"{'='*98}\n")

    means = {'CoG': []}
    stds  = {'CoG': []}
    for k in loaded_models.keys():
        means[k] = []
        stds[k]  = []

    print(f"{'D/r0':<8} | {'RMSE CoG (rad)':<18} | {'Mejor SpotNet':<16} | {'Ganancia vs CoG'}")
    print("-" * 75)

    for d_val in d_over_r0_list:
        # Desviacion estandar de cada modo de Noll segun ley (D/r0)^(5/6)
        # Noll formula: <a_j^2> = C_j * (D/r0)^(5/3) rad^2
        # std_j (en rad) = sqrt(C_j) * (D/r0)^(5/6)
        sigma_modes_rad = np.sqrt(NOLL_COEFFICIENTS) * (d_val ** (5.0 / 6.0))
        # En ondas lambda:
        sigma_modes_lambda = sigma_modes_rad / (2.0 * np.pi)

        cog_iter = []
        snet_iter = {k: [] for k in loaded_models.keys()}

        for it in range(args.iter):
            seed_atm = int(d_val * 1000 + it * 3571 + 101)
            rng_atm = np.random.default_rng(seed_atm)

            # Generar realizacion estocastica de coeficientes de Kolmogorov para Z2..Z10
            # m va de 1 a 9 (correspondiente a Z2..Z10 en indexacion 1-based)
            z_amps_lambda = np.zeros(10, dtype=np.float64)
            for m in range(1, 10):
                z_amps_lambda[m] = rng_atm.normal(0.0, sigma_modes_lambda[m])

            # Sintetizar aberracion 2D
            Zab = np.zeros((Nsq, Nsq), dtype=np.float64)
            for m in range(1, 10):
                Zab += z_amps_lambda[m] * Z_full[m]

            phi_ab = 2.0 * np.pi * Zab

            phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
                X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
            )
            phase_total[mask_total] += phi_ab[mask_total]
            phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
            Uin = mask_total * np.exp(1j * phase_wrapped)

            If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

            # Frente de onda teorico para calculo del error RMS de fase
            phi_in = np.zeros(rhor.shape, dtype=np.float64)
            for m in range(1, 10):
                phi_in += z_amps_lambda[m] * Zgrid[..., m]
            phi_in *= 2.0 * np.pi
            phi_in[~mask_pupil_eval] = np.nan

            # Ruido CMOS en detector
            seed_det = seed_atm + 777
            np.random.seed(seed_det)
            torch.manual_seed(seed_det)

            If_noisy = apply_detector_noise(
                If_clean,
                Phi=5.0e8,
                t_exp=1.0,
                eta=0.7,
                sigma_read=30.0,
                N_FWC=30000.0
            )

            dynamic_centers, _ = pretrack_vortex_patchnet(If_noisy, ref_centroids)

            # 1. Medicion CoG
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

            # 2. Medicion SpotNet para cada modelo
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
        means['CoG'].append(m_c)
        stds['CoG'].append(s_c)

        best_m = None
        best_val = float('inf')
        for k in loaded_models.keys():
            m_s = float(np.mean(snet_iter[k]))
            s_s = float(np.std(snet_iter[k]))
            means[k].append(m_s)
            stds[k].append(s_s)
            if m_s < best_val:
                best_val = m_s
                best_m = k

        gain = ((m_c - best_val) / m_c) * 100.0
        sign_str = "+" if gain >= 0 else ""
        print(f"{d_val:<8.1f} | {m_c:.4f} ± {s_c:.4f}   | {best_m} ({best_val:.4f})  | {sign_str}{gain:.2f}%")

    print("\n" + "="*115)
    header_models = " | ".join([f"{k:<8}" for k in loaded_models.keys()])
    print(f"{'D/r0':<8} | {'CoG':<8} | {header_models}")
    print("-" * 115)
    for i, d_val in enumerate(d_over_r0_list):
        row_str = f"{d_val:<8.1f} | {means['CoG'][i]:<8.4f} | "
        vals = []
        for k in loaded_models.keys():
            val = means[k][i]
            star = "*" if val < means['CoG'][i] else " "
            vals.append(f"{val:.4f}{star:<3}")
        row_str += " | ".join(vals)
        print(row_str)
    print("="*115)
    print("(*) Indica que el modelo supero a CoG.")

    # Guardar CSV
    csv_file = os.path.join(output_dir, "datos_sweep_turbulencia_kolmogorov.csv")
    with open(csv_file, 'w', encoding='utf-8') as f:
        cols = ["D_over_r0", "CoG_mean", "CoG_std"]
        for k in loaded_models.keys():
            cols.extend([f"{k}_mean", f"{k}_std"])
        f.write(",".join(cols) + "\n")
        for i, d_val in enumerate(d_over_r0_list):
            row = [f"{d_val:.2f}", f"{means['CoG'][i]:.6f}", f"{stds['CoG'][i]:.6f}"]
            for k in loaded_models.keys():
                row.extend([f"{means[k][i]:.6f}", f"{stds[k][i]:.6f}"])
            f.write(",".join(row) + "\n")
    print(f"\nDatos CSV guardados en: {csv_file}")

    # Grafico con paleta estetica y barras de error
    plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 11})
    fig, ax1 = plt.subplots(figsize=(12, 7), dpi=300)

    ax1.errorbar(
        d_over_r0_list, means['CoG'], yerr=stds['CoG'],
        fmt='--D', color='#111111', ecolor='#555555',
        elinewidth=1.2, capsize=4, capthick=1.0,
        linewidth=2.4, markersize=7, alpha=0.9,
        label='CoG (Centro de Gravedad)', zorder=5
    )

    color_map = {
        'v15': '#1F77B4',  # Azul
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
        'v15': 'o', 'v23': 'v', 'v24': 'P', 'v25': 'X',
        'v28': 'h', 'v29': 'd', 'v30': '*', 'v31': 'H', 'v32': 'p'
    }

    for k in loaded_models.keys():
        c = color_map.get(k, '#7F7F7F')
        m = marker_map.get(k, 'o')
        lw = 2.6 if k in ['v28', 'v29'] else 1.8
        ms = 7 if k in ['v28', 'v29'] else 5
        ax1.errorbar(
            d_over_r0_list, means[k], yerr=stds[k],
            fmt=f'-{m}', color=c, ecolor=c,
            elinewidth=1.0, capsize=3, capthick=0.8,
            linewidth=lw, markersize=ms, alpha=0.9,
            label=f'SpotNet {k}', zorder=4
        )

    ax1.set_xlabel('Fuerza de Turbulencia Atmosférica ($D/r_0$)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('RMSE de Fase Reconstruida (rad)', fontsize=12, fontweight='bold', color='black')
    ax1.set_title(
        'Rendimiento ante Turbulencia Atmosférica Kolmogorov Multimodal (Z2 a Z10 simultáneos)\n'
        'CoG vs Grupo de Élite SpotNet (t_exp = 1.0 s, $\\Phi = 5.0\\times 10^8$ fot/s, CMOS calibrado)',
        fontsize=13, fontweight='bold', pad=14
    )
    ax1.grid(True, which='both', linestyle='--', linewidth=0.6, alpha=0.6)

    ax2 = ax1.twinx()
    y1, y2 = ax1.get_ylim()
    ax2.set_ylim(y1 / (2.0 * np.pi), y2 / (2.0 * np.pi))
    ax2.set_ylabel('RMSE de Fase (ondas $\\lambda$)', fontsize=12, fontweight='bold', color='#444444')

    ax1.legend(loc='upper left', frameon=True, framealpha=0.92, facecolor='white', edgecolor='#cccccc', fontsize=9.5)
    fig.tight_layout()

    png_file = os.path.join(output_dir, "grafico_sweep_turbulencia_kolmogorov.png")
    fig.savefig(png_file, dpi=300)
    plt.close(fig)
    print(f"Grafico guardado en: {png_file}\n")


if __name__ == '__main__':
    main()

