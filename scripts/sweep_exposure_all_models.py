"""
scripts/sweep_exposure_all_models.py

Barrido Comparativo de Tiempo de Exposición (t_exp) para TODOS los Modelos SpotNet
(v14 a v27) y Centro de Gravedad (CoG) bajo ruido CMOS IDÉNTICO.

Características Técnicas Idénticas a sweep_exposure_time.py:
  - Aberración base fija: Z4 (Defocus) = 2.0 lambda (12.566 rad).
  - Flujo fotónico constante: Phi = 5e8 fot/s.
  - Pre-tracking dinámico: PatchNet (CNN Global) idéntico para todos los estimadores.
  - Múltiples iteraciones de ruido estocástico por cada tiempo de exposición (iteraciones = 4).
  - Cálculo riguroso de MEDIA y DESVIACIÓN ESTÁNDAR (barras de error verticales yerr).
  - Gráfico idéntico con eje dual (RMSE en radianes a la izquierda, y en ondas lambda a la derecha).

Salidas:
  - Gráfico de alta resolución (300 DPI): 'grafico_sweep_all_models_v14_v27.png'
  - Tabla de datos CSV completa: 'datos_sweep_all_models_v14_v27.csv'

Uso:
    python scripts/sweep_exposure_all_models.py
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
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
    zernike_noll_derivatives,
    zernike_noll_derivatives_cartesian
)
from functions.rms_phase_error import rms_phase_error
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from inferencia.model_spotnet_5C import SpotNet5C


def find_model_path(model_name):
    # Buscar EXCLUSIVAMENTE en inferencia/ (ignora inferencia/models/ para que solo compitan los activos)
    p = os.path.join(base_dir, 'inferencia', model_name)
    if os.path.exists(p):
        return p
    return None


def main():
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"No se encontró {ref_file}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDispositivo activo: {device}")

    # 1. Cargar metadatos
    data = np.load(ref_file)
    ref_centroids = data['ref_centroids']
    cx_list       = data['cx_list']
    cy_list       = data['cy_list']
    idx_central   = int(data['idx_central'])
    Nsq           = int(data['Nsq'])
    px = float(data['px']); py = float(data['py'])
    nx = float(data['nx']); ny = float(data['ny']); s = float(data['s'])
    l  = int(data['l']) if 'l' in data else 1
    R  = int(data['R'])
    total_w       = float(data['total_w'])
    pad_factor    = float(data['pad_factor'])
    win           = int(data['win'])

    # 2. Cargar todos los modelos disponibles v14 a v32
    model_versions = list(range(14, 33))
    loaded_models = {}
    print("\nCargando modelos SpotNet en memoria GPU...")

    for v in model_versions:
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
        print("Error: No se encontró ningún modelo para evaluar.")
        return

    # 3. Propagación Óptica de Referencia y Aberración Base Z4 = 2.0 lambda
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    # 3. Definir aberración modal dinámica (Usa directamente zernike_modes y zernike_amps)
    # zernike_modes = [2,3,4,5,6,7,8,9,10]
    # zernike_amps  = [2.3,-2.4,2.0,0.7,0.2,1.0,0.8,0.5,-0.3]

    zernike_modes = [4]
    zernike_amps  = [2]
  # Amplitudes correspondientes en ondas (lambda)

    Rnorm = total_w / 2.0
    rho   = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Sintetizar la aberración Zab sumando dinámicamente todos los modos configurados
    Zab = np.zeros(rho.shape, dtype=float)
    for m, amp in zip(zernike_modes, zernike_amps):
        Zab += amp * zernike_noll_single_mode(rho, theta, m)
    Zab[rho > 1] = 0.0

    phi_ab = 2.0 * np.pi * Zab
    phase_total[mask_total] += phi_ab[mask_total]
    phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
    Uin = mask_total * np.exp(1j * phase_wrapped)

    print("\nPropagando campo óptico al plano de Fourier (Fraunhofer)...")
    If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    # Base modal analítica y rejilla para reconstrucción rigurosa de frente de onda RMS
    A_recon = zernike_noll_derivatives(cx_list, cy_list, Rnorm)

    xr = np.linspace(-Rnorm, Rnorm, 200)
    yr = np.linspace(-Rnorm, Rnorm, 200)
    xr_grid, yr_grid = np.meshgrid(xr, yr)
    rhor = np.sqrt(xr_grid**2 + yr_grid**2) / Rnorm
    thetar = np.arctan2(yr_grid, xr_grid)
    mask_pupil = rhor <= 1.0

    Zgrid = zernike_noll_basis(rhor, thetar)
    phi_in = np.zeros(rhor.shape, dtype=float)
    for m, amp in zip(zernike_modes, zernike_amps):
        phi_in += amp * Zgrid[..., m - 1]
    phi_in *= 2.0 * np.pi
    phi_in[~mask_pupil] = np.nan

    z_desc = " + ".join([f"Z{m}={a:.1f}λ" for m, a in zip(zernike_modes, zernike_amps)])

    # 4. Parámetros del Barrido
    t_exp_list = [0.05, 0.10, 0.20, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00, 5.00]
    phi_flux = 5.0e8
    iteraciones = 4  # Para calcular barras de error (media y desviación estándar)

    print(f"\n{'='*95}")
    print(f"   BARRIDO COMPARATIVO DE EXPOSICIÓN (CoG vs {len(loaded_models)} MODELOS SPOTNET)")
    print(f"{'='*95}")
    print(f"  Flujo fotónico (Phi):   {phi_flux:.1e} fot/s")
    print(f"  Modo Evaluado:          {z_desc}")
    print(f"  Pre-tracking:           PatchNet (Idéntico para todos)")
    print(f"  Iteraciones por t_exp:  {iteraciones} realizaciones estocásticas de ruido")
    print(f"  Barras de error:        Desviación estándar vertical (yerr) calculada rigurosamente")
    print(f"{'='*95}\n")

    # Almacén de estadísticas: medias y desviaciones estándar
    means = {'CoG': []}
    stds  = {'CoG': []}
    for m_tag in loaded_models.keys():
        means[m_tag] = []
        stds[m_tag]  = []

    print(f"{'t_exp (s)':<10} | {'RMSE CoG (rad)':<18} | {'Mejor SpotNet':<15} | {'Ganancia vs CoG':<15}")
    print("-" * 65)

    for t_idx, t_exp in enumerate(t_exp_list):
        # Listas locales para acumular las 'iteraciones' de este t_exp
        cog_local = []
        snet_locals = {m_tag: [] for m_tag in loaded_models.keys()}

        for it in range(iteraciones):
            # Semilla controlada: garantiza que TODOS los modelos vean EXACTAMENTE la misma imagen con ruido
            seed_val = int(t_exp * 1000) * 100 + it
            np.random.seed(seed_val)
            torch.manual_seed(seed_val)

            If_noisy = apply_detector_noise(
                If_clean,
                Phi=phi_flux,
                t_exp=t_exp,
                eta=0.7,
                sigma_read=30.0,
                N_FWC=30000.0
            )

            # Pre-tracking común con PatchNet sobre la imagen ruidosa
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
            Wrec_cog[~mask_pupil] = np.nan
            err_cog, _, _ = rms_phase_error(phi_in, Wrec_cog, mask=mask_pupil, remove_piston=True)
            cog_local.append(float(err_cog))

            # 2. Medición con cada modelo SpotNet sobre la misma imagen ruidosa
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
                Wrec_spot[~mask_pupil] = np.nan
                err_spot, _, _ = rms_phase_error(phi_in, Wrec_spot, mask=mask_pupil, remove_piston=True)
                snet_locals[m_tag].append(float(err_spot))

        # Calcular media y desviación estándar para CoG
        m_cog = float(np.mean(cog_local))
        s_cog = float(np.std(cog_local))
        means['CoG'].append(m_cog)
        stds['CoG'].append(s_cog)

        # Calcular media y desviación estándar para cada modelo
        best_m = float('inf')
        best_tag = ''
        for m_tag in loaded_models.keys():
            m_val = float(np.mean(snet_locals[m_tag]))
            s_val = float(np.std(snet_locals[m_tag]))
            means[m_tag].append(m_val)
            stds[m_tag].append(s_val)
            if m_val < best_m:
                best_m = m_val
                best_tag = m_tag

        gain = ((m_cog - best_m) / m_cog) * 100.0
        gain_str = f"{gain:+.2f}%" if gain >= 0 else f"{gain:.2f}%"
        print(f"{t_exp:<10.2f} | {m_cog:.4f} ± {s_cog:.4f}   | {best_tag} ({best_m:.4f})  | {gain_str:<15}")

    # 5. Imprimir Matriz Completa en Consola
    print(f"\n{'='*120}")
    print("TABLA COMPARATIVA DETALLADA DE MEDIAS (RMSE en rad):")
    header = f"{'t_exp (s)':<10} | {'CoG':<9}"
    for m_tag in loaded_models.keys():
        header += f" | {m_tag:<8}"
    print(header)
    print("-" * 120)

    for t_idx, t_exp in enumerate(t_exp_list):
        row = f"{t_exp:<10.2f} | {means['CoG'][t_idx]:<9.4f}"
        for m_tag in loaded_models.keys():
            val = means[m_tag][t_idx]
            tag_str = f"{val:.4f}*" if val < means['CoG'][t_idx] else f"{val:.4f} "
            row += f" | {tag_str:<8}"
        print(row)
    print(f"{'='*120}")
    print("(*) Indica que el modelo superó a CoG.")

    # 6. Guardar Archivo CSV
    csv_file = os.path.join(base_dir, 'datos_sweep_all_models_v14_v27.csv')
    with open(csv_file, 'w', encoding='utf-8') as f:
        cols = ['t_exp_s', 'CoG_mean', 'CoG_std']
        for m_tag in loaded_models.keys():
            cols.extend([f"{m_tag}_mean", f"{m_tag}_std"])
        f.write(','.join(cols) + '\n')

        for t_idx, t_exp in enumerate(t_exp_list):
            row_vals = [f"{t_exp:.2f}", f"{means['CoG'][t_idx]:.6f}", f"{stds['CoG'][t_idx]:.6f}"]
            for m_tag in loaded_models.keys():
                row_vals.extend([f"{means[m_tag][t_idx]:.6f}", f"{stds[m_tag][t_idx]:.6f}"])
            f.write(','.join(row_vals) + '\n')
    print(f"\nDatos guardados exitosamente en CSV: '{csv_file}'")

    # 7. Graficar con Barras de Error Verticales (yerr) y Formato idéntico a sweep_exposure_time
    png_file = os.path.join(base_dir, 'grafico_sweep_all_models_v14_v27.png')
    fig, ax1 = plt.subplots(figsize=(15.5, 8.5), dpi=300)

    # 7a. Curva CoG destacada en NEGRO para que no compita con ningún color de SpotNet
    ax1.errorbar(
        t_exp_list, means['CoG'], yerr=stds['CoG'],
        fmt='--o', markersize=7.0, linewidth=2.6, color='#000000',
        ecolor='#000000', elinewidth=1.8, capsize=4, capthick=1.5,
        label='Centro de Gravedad (CoG + PatchNet)', zorder=15
    )

    # 7b. Paleta rica, altamente diferenciada y variada (Rojo Carmesí, Azul Eléctrico, Oro, Verde Esmeralda, etc.)
    distinct_colors = {
        'v15': '#1F77B4',  # Azul Rey clásico
        'v20': '#2CA02C',  # Verde Esmeralda
        'v21': '#17BECF',  # Cian / Turquesa brillante
        'v23': '#8C564B',  # Marrón / Café (para dejar el rojo a v31)
        'v24': '#FF7F0E',  # Naranja ámbar
        'v25': '#9467BD',  # Púrpura elegante
        'v26': '#7F7F7F',  # Gris
        'v27': '#BCBD22',  # Oro / Lima
        'v28': '#E377C2',  # Magenta / Rosa
        'v29': '#AEC7E8',  # Azul pastel
        'v30': '#00CC96',  # Verde Menta Brillante (Modelo v30 Definitivo)
        'v31': '#D62728',  # Rojo Intenso (From Scratch)
        'v32': '#FFD700',  # Amarillo Oro Brillante (Especialista Modos Puros)
    }

    # Marcadores geométricos variados para máxima legibilidad
    markers = {
        'v15': 'o', 'v20': '^', 'v21': 's', 'v23': 'D',
        'v24': 'v', 'v25': 'P', 'v26': 'X', 'v27': 'p',
        'v28': '*', 'v29': 'h', 'v30': 'd', 'v31': 'H', 'v32': 'p'
    }

    for idx, (m_tag, m_means) in enumerate(loaded_models.items()):
        vals = means[m_tag]
        errs = stds[m_tag]

        # Destacar los modelos clave como v15 y v28
        is_highlight = m_tag in ['v15', 'v28', 'v23', 'v25']
        lw = 2.4 if is_highlight else 1.5
        alpha = 1.0 if is_highlight else 0.80
        cap = 4 if is_highlight else 2
        col = distinct_colors.get(m_tag, '#555555')
        mark = markers.get(m_tag, '.')

        ax1.errorbar(
            t_exp_list, vals, yerr=errs,
            fmt=f'-{mark}', markersize=7.0 if is_highlight else 5.0,
            linewidth=lw, color=col, ecolor=col,
            elinewidth=1.2, capsize=cap, capthick=1.0, alpha=alpha,
            label=f'SpotNet {m_tag}', zorder=10 if is_highlight else 5
        )

    # Formateo del Eje X en escala logarítmica y ticks literales (ej: 0.05s, 1s, 5s)
    ax1.set_xscale('log')
    def format_seconds(x, pos):
        return f"{x:g}s"
    ax1.xaxis.set_major_formatter(FuncFormatter(format_seconds))
    ax1.set_xticks(t_exp_list)
    ax1.get_xaxis().set_tick_params(which='minor', size=0)

    ax1.set_xlabel('Tiempo de Exposición (segundos)', fontsize=12, fontweight='bold', labelpad=10, color='#222222')
    ax1.set_ylabel('Error RMS de Frente de Onda - RMSE (rad)', fontsize=12, fontweight='bold', color='#1D3557', labelpad=10)
    ax1.tick_params(axis='both', which='major', labelsize=10.5, colors='#333333')
    ax1.grid(True, linestyle=':', alpha=0.6)

    # Margen del eje Y (escala log para apreciar el orden de magnitud)
    ax1.set_yscale('log')

    # Eje secundario derecho en Ondas (lambda)
    ax2 = ax1.twinx()
    ax2.set_ylabel('Error RMS en Longitudes de Onda ($\\lambda$)', fontsize=12, fontweight='bold', color='#457B9D', labelpad=10)
    y1_bottom, y1_top = ax1.get_ylim()
    ax2.set_yscale('log')
    ax2.set_ylim(y1_bottom / (2.0 * np.pi), y1_top / (2.0 * np.pi))
    ax2.tick_params(axis='y', labelsize=10.5, colors='#457B9D')
    ax2.grid(False)

    # Títulos
    fig.suptitle(
        'Comparativa Exhaustiva: Centro de Gravedad vs SpotNet (v14 a v27)\nSensibilidad al Tiempo de Exposición bajo Ruido CMOS Idéntico',
        fontsize=13.5, fontweight='bold', y=0.98, color='#111111'
    )
    ax1.set_title(
        f'Aberración [{z_desc}] | Flujo $\\Phi = {phi_flux:.1e}$ fot/s | Pre-Tracking: PatchNet',
        fontsize=10.5, color='#555555', pad=10
    )

    # Leyenda limpia en 2 columnas fuera del área de datos
    ax1.legend(
        bbox_to_anchor=(1.08, 1), loc='upper left',
        fontsize=9.5, frameon=True, facecolor='#FFFFFF', edgecolor='#BBBBBB', framealpha=0.95,
        ncol=1
    )

    plt.tight_layout(rect=[0, 0, 0.88, 0.95])
    plt.savefig(png_file, dpi=300)
    plt.close()
    print(f"Gráfico de alta resolución con barras de error guardado en: '{png_file}'\n")


if __name__ == '__main__':
    main()
