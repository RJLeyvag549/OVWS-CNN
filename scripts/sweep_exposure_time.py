"""
scripts/sweep_exposure_time.py

Barrido de Tiempo de Exposición (t_exp de 0.01s a 20s) para la combinación crítica de Zernikes:
- Modos: [3, 6, 8] (Tilt Y, Astigmatismo V, Coma H)
- Amplitudes: [-3.50, 2.50, 3.50] en lambda
- Flujo fotónico constante: Phi = 5e8 fot/s
- Pre-tracking: PatchNet (CNN Global)
- Comparación: CoG vs SpotNet (vPatchNet y v17)
- Salida: Gráficos de alta resolución (300 DPI) para presentación en PPT.

Uso:
    python scripts/sweep_exposure_time.py
    python scripts/sweep_exposure_time.py --model spotnet_model_vPatchNet.pth
"""

import os
import sys
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

# Asegurar importación de módulos del proyecto
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.locate_spotnet_centroids import locate_spotnet_centroids
from functions.load_spotnet_cli import load_spotnet_cli
from functions.apply_detector_noise import apply_detector_noise
from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_basis,
    zernike_noll_derivatives,
    zernike_noll_derivatives_cartesian
)
from functions.rms_phase_error import rms_phase_error
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet


def run_exposure_sweep(
    model_name='spotnet_model_v15.pth',
    phi_flux=5e8,
    output_png='grafico_tiempo_exposicion.png',
    output_csv='datos_sweep_tiempo_exposicion_rmse.csv'
):
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"No se encontró {ref_file}")

    # 1. Cargar datos de referencia del sensor
    data = np.load(ref_file)
    ref_centroids = data['ref_centroids']
    cx_list       = data['cx_list']
    cy_list       = data['cy_list']
    idx_central   = int(data['idx_central'])
    Nx = int(data['Nx']); Ny = int(data['Ny']); Nsq = int(data['Nsq'])
    px = float(data['px']); py = float(data['py'])
    nx = float(data['nx']); ny = float(data['ny']); s = float(data['s'])
    l  = int(data['l']) if 'l' in data else 0
    R  = int(data['R'])
    total_w = float(data['total_w'])
    pad_factor = float(data['pad_factor'])
    win = int(data['win'])

    # 2. Cargar modelo SpotNet con búsqueda flexible
    candidates = [
        model_name,
        os.path.join(base_dir, 'inferencia', model_name),
        os.path.join(base_dir, 'inferencia', 'models', model_name),
        os.path.join(base_dir, model_name)
    ]
    model_path = None
    for cand in candidates:
        if os.path.exists(cand):
            model_path = cand
            break

    if model_path is None:
        raise FileNotFoundError(
            f"No se encontró el modelo '{model_name}'. "
            f"Verifica que el archivo exista en 'inferencia/' (ej. spotnet_model_v15.pth, spotnet_model_v17.pth)."
        )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from inferencia.model_spotnet_5C import SpotNet5C
    patch_size = 128
    model = SpotNet5C(patch_size=patch_size).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Modelo cargado en dispositivo: {device}")

    # 3. Definir aberración Zernike y construir máscara
    zernike_modes = [4]
    zernike_amps  = [2]

    # Texto dinámico de los modos Zernike para consola y gráfico
    zernike_str_list = [f"Z_{m}={a:+.2f}\\lambda" for m, a in zip(zernike_modes, zernike_amps)]
    zernike_label = ", ".join(zernike_str_list)

    print(f"\n{'='*75}")
    print(f"   BARRIDO DE TIEMPO DE EXPOSICIÓN (t_exp) vs RMSE")
    print(f"{'='*75}")
    print(f"  Flujo fotónico (Phi):      {phi_flux:.1e} fotones/s")
    print(f"  Modos Zernike evaluados:   {zernike_modes} -> {zernike_amps} lambda")
    print(f"  Pre-tracking:              PatchNet (CNN Global)")
    print(f"  Modelo SpotNet:            {model_name}")
    print(f"{'='*75}\n")

    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    Rnorm = total_w / 2.0
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    Zab = np.zeros(rho.shape, dtype=float)
    for k in range(len(zernike_modes)):
        Zab += zernike_amps[k] * zernike_noll_single_mode(rho, theta, zernike_modes[k])
    Zab[rho > 1] = 0

    phi_ab = 2.0 * np.pi * Zab
    phase_total[mask_total] += phi_ab[mask_total]
    phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
    Uin = mask_total * np.exp(1j * phase_wrapped)

    # 4. Propagación al plano de Fourier óptico limpio
    print("Propagando frente de onda al plano de Fourier...")
    If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    # Base modal analítica de reconstrucción
    A_recon = zernike_noll_derivatives(cx_list, cy_list, Rnorm)

    # Rejilla para cálculo riguroso del frente de onda RMS
    xr = np.linspace(-Rnorm, Rnorm, 200)
    yr = np.linspace(-Rnorm, Rnorm, 200)
    xr_grid, yr_grid = np.meshgrid(xr, yr)
    rhor = np.sqrt(xr_grid**2 + yr_grid**2) / Rnorm
    thetar = np.arctan2(yr_grid, xr_grid)
    mask_pupil = rhor <= 1.0

    Zgrid = zernike_noll_basis(rhor, thetar)
    phi_in = np.zeros(rhor.shape, dtype=float)
    for k in range(len(zernike_modes)):
        phi_in += zernike_amps[k] * Zgrid[..., zernike_modes[k] - 1]
    phi_in *= 2.0 * np.pi
    phi_in[~mask_pupil] = np.nan

    # 5. Lista de tiempos de exposición para el barrido
    t_exp_list = [
        0.05, 0.10, 0.20, 0.50, 
        1.0, 1.5, 2.0, 3.0, 4.0, 5.0
    ]

    rmse_cog_rad = []
    rmse_cog_std_rad = []
    rmse_cog_wav = []
    rmse_snet_rad = []
    rmse_snet_std_rad = []
    rmse_snet_wav = []
    disc_cog_snet = []

    print(f"\nIniciando barrido sobre {len(t_exp_list)} valores de tiempo de exposición...\n")
    print(f"{'t_exp (s)':>10} | {'Fotones/px (~)':>15} | {'RMSE CoG (rad)':>15} | {'RMSE SpotNet (rad)':>19} | {'Ganancia SpotNet':>18}")
    print("-" * 85)

    iteraciones = 4

    for t_exp in t_exp_list:
        cog_local = []
        snet_local = []
        disc_local = []

        for it in range(iteraciones):
            If_noisy = apply_detector_noise(If_clean, Phi=phi_flux,
                t_exp=t_exp,
                eta=0.7,
                sigma_read=30.0,
                N_FWC=30000.0
            )

            dynamic_centers, _ = pretrack_vortex_patchnet(If_noisy, ref_centroids)

            # 1. Medición con CoG (usando override_centers con PatchNet para comparación justa y sin desborde)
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
            Wrec_cog[~mask_pupil] = np.nan
            err_cog, _, _= rms_phase_error(phi_in, Wrec_cog, mask=mask_pupil, remove_piston=True)
            cog_local.append(float(err_cog))

            # 2. Medición con SpotNet
            meas_snet = locate_spotnet_centroids(
                If_noisy,
                ax_list=ax_list,
                ay_list=ay_list,
                Nx_pad=Nx_pad,
                Ny_pad=Ny_pad,
                patch_size=patch_size,
                model=model,
                device=device,
                override_centers=dynamic_centers
            )
            delta_snet = meas_snet - ref_centroids
            dWdx_snet = 2.0 * np.pi * delta_snet[:, 1] / Nx_pad
            dWdy_snet = 2.0 * np.pi * delta_snet[:, 0] / Ny_pad
            s_snet = np.concatenate([dWdx_snet, dWdy_snet])
            z_snet_rad, _, _, _ = np.linalg.lstsq(A_recon, s_snet, rcond=None)
            Wrec_snet = np.sum(Zgrid * z_snet_rad.reshape(1, 1, 10), axis=2)
            Wrec_snet[~mask_pupil] = np.nan
            err_snet, _, _ = rms_phase_error(phi_in, Wrec_snet, mask=mask_pupil, remove_piston=True)
            snet_local.append(float(err_snet))

            disc_local.append(float(np.mean(np.linalg.norm(meas_snet - meas_cog, axis=1))))

        # Promediar las iteraciones y calcular desviación estándar para este t_exp
        err_cog_prom = float(np.mean(cog_local))
        err_cog_std  = float(np.std(cog_local))
        err_snet_prom = float(np.mean(snet_local))
        err_snet_std  = float(np.std(snet_local))
        disc_prom = float(np.mean(disc_local))

        rmse_cog_rad.append(err_cog_prom)
        rmse_cog_std_rad.append(err_cog_std)
        rmse_cog_wav.append(err_cog_prom / (2.0 * np.pi))

        rmse_snet_rad.append(err_snet_prom)
        rmse_snet_std_rad.append(err_snet_std)
        rmse_snet_wav.append(err_snet_prom / (2.0 * np.pi))
        disc_cog_snet.append(disc_prom)

        gain_pct = (1.0 - err_snet_prom / err_cog_prom) * 100.0
        n_photons_est = phi_flux * t_exp / (Nx_pad * Ny_pad)

        print(f"{t_exp:>10.2f} | {n_photons_est:>15.1f} | {err_cog_prom:>9.4f} ± {err_cog_std:<5.3f} | {err_snet_prom:>10.4f} ± {err_snet_std:<5.3f} | {gain_pct:>+17.2f}%")

    # 6. Guardar datos en archivo CSV para registro
    csv_path = os.path.join(base_dir, output_csv)
    header = "t_exp_s,rmse_cog_rad,rmse_cog_std_rad,rmse_snet_rad,rmse_snet_std_rad,discrepancia_px\n"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(header)
        for i in range(len(t_exp_list)):
            f.write(f"{t_exp_list[i]},{rmse_cog_rad[i]},{rmse_cog_std_rad[i]},{rmse_snet_rad[i]},{rmse_snet_std_rad[i]},{disc_cog_snet[i]}\n")
    print(f"\nDatos numéricos guardados en: '{csv_path}'")

    # 7. Generación del gráfico con diseño profesional para PPT / Tesis
    plt.style.use('default')
    fig, ax1 = plt.subplots(figsize=(11, 6.5), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax1.set_facecolor('#FAFAFA')

    # Grid sutil y elegante
    ax1.grid(True, which="major", ls="--", lw=0.7, color='#CCCCCC', alpha=0.8)
    ax1.grid(True, which="minor", ls=":", lw=0.4, color='#E0E0E0', alpha=0.6)

    # Curvas principales con barras de error verticales formales (Error Bars ±1σ)
    eb_cog = ax1.errorbar(
        t_exp_list, rmse_cog_rad, yerr=rmse_cog_std_rad,
        fmt='-o', markersize=6.5, linewidth=2.0, color='#E63946',
        ecolor='#E63946', elinewidth=1.6, capsize=4, capthick=1.4,
        label='CoG (Centro de Gravedad + PatchNet)', zorder=4
    )

    eb_snet = ax1.errorbar(
        t_exp_list, rmse_snet_rad, yerr=rmse_snet_std_rad,
        fmt='-s', markersize=6.5, linewidth=2.2, color='#1D3557',
        ecolor='#1D3557', elinewidth=1.6, capsize=4, capthick=1.4,
        label=f'SpotNet ({os.path.splitext(model_name)[0]} + PatchNet)', zorder=5
    )

    ax1.set_xscale('log')
    # Formateo explícito de los valores del eje X en segundos literales
    from matplotlib.ticker import FuncFormatter
    def format_seconds(x, pos):
        return f"{x:g}s"

    ax1.xaxis.set_major_formatter(FuncFormatter(format_seconds))
    ax1.set_xticks(t_exp_list)
    ax1.get_xaxis().set_tick_params(which='minor', size=0)  # ocultar ticks menores confusos
    
    ax1.set_xlabel('Tiempo de Exposición (segundos)', fontsize=12, fontweight='bold', labelpad=10, color='#222222')
    ax1.set_ylabel('Error RMS de Frente de Onda - RMSE (rad)', fontsize=12, fontweight='bold', color='#1D3557', labelpad=10)
    ax1.tick_params(axis='both', which='major', labelsize=11, colors='#333333')

    # Ajustar margen superior del eje Y para que nada tape las curvas
    y_max = max(np.max(rmse_cog_rad), np.max(rmse_snet_rad))
    y_min = min(np.min(rmse_cog_rad), np.min(rmse_snet_rad))
    ax1.set_ylim(max(0, y_min * 0.85), y_max * 1.28)

    # Eje secundario derecho (RMSE en Ondas / Lambda)
    ax2 = ax1.twinx()
    ax2.set_ylabel('Error RMS en Longitudes de Onda ($\\lambda$)', fontsize=12, fontweight='bold', color='#457B9D', labelpad=10)
    y1_bottom, y1_top = ax1.get_ylim()
    ax2.set_ylim(y1_bottom / (2.0 * np.pi), y1_top / (2.0 * np.pi))
    ax2.tick_params(axis='y', labelsize=11, colors='#457B9D')
    ax2.grid(False)

    # Título limpio y formal de paper/tesis
    fig.suptitle(
        'Sensibilidad al Tiempo de Exposición bajo Ruido CMOS Realista (OVWS, $l=1$)',
        fontsize=14, fontweight='bold', y=0.98, color='#111111'
    )
    ax1.set_title(
        f'Aberración [{zernike_label}]  |  Flujo $\\Phi = {phi_flux:.1e}$ fot/s  |  Pre-Tracking: PatchNet',
        fontsize=10.5, color='#555555', pad=10
    )

    # Leyenda limpia en la parte superior izquierda (sin tapar los datos)
    lines = [eb_cog, eb_snet]
    labels = [l.get_label() for l in lines]
    leg = ax1.legend(
        lines, labels, loc='upper left',
        fontsize=11, frameon=True, facecolor='#FFFFFF', edgecolor='#BBBBBB', framealpha=0.95
    )
    leg.get_frame().set_boxstyle("round,pad=0.5")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_path = os.path.join(base_dir, output_png)
    fig.savefig(png_path, dpi=300)
    print(f"Gráfico de alta resolución guardado en: '{png_path}'")

    if '--show' in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Barrido de Tiempo de Exposición vs RMSE")
    parser.add_argument('--model', type=str, default='spotnet_model_v15.pth',
                        help="Modelo SpotNet (.pth) a evaluar")
    parser.add_argument('--phi', type=float, default=5e8,
                        help="Flujo de fotones (fotones/s)")
    parser.add_argument('--output_png', type=str, default='grafico_tiempo_exposicion.png',
                        help="Nombre del PNG generado")
    parser.add_argument('--output_csv', type=str, default='datos_tiempo_exposicion_rmse.csv',
                        help="Nombre del CSV con datos numéricos")
    parser.add_argument('--show', action='store_true',
                        help="Mostrar ventana interactiva")
    args = parser.parse_args()

    run_exposure_sweep(
        model_name=args.model,
        phi_flux=args.phi,
        output_png=args.output_png,
        output_csv=args.output_csv
    )

