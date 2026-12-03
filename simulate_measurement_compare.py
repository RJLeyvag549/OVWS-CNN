"""
simulate_measurement_compare.py

Simula la medición completa de un frente de onda aberrado (Zernike) y realiza
una comparación lado a lado entre:
1. Algoritmo Tradicional de Centro de Gravedad (CoG)
2. Red Neuronal SpotNet 64px (Modelo Oficial 50k: spotnet_model_64_50k.pth)

Genera gráficos comparativos de:
- Localización y vectores de desplazamiento de spots (CoG vs SpotNet).
- Campo vectorial de gradientes reconstruidos.
- Frente de onda original vs Reconstrucción CoG vs Reconstrucción SpotNet.
- Mapa de error residual |Entrada - Reconstrucción| para ambos métodos.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.locate_spotnet_centroids import locate_spotnet_centroids
from functions.load_spotnet_cli import load_spotnet_cli
from functions.apply_detector_noise import apply_detector_noise
from functions.zernike_noll import zernike_noll_single_mode, zernike_noll_basis, zernike_noll_derivatives, zernike_noll_derivatives_cartesian
from functions.rms_phase_error import rms_phase_error
from functions.pretrack_vortex_hungarian import pretrack_vortex_hungarian
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet


def main():
    ref_file = os.path.join(os.path.dirname(__file__), 'ref_data.npz')
    if not os.path.exists(ref_file):
        print(f"Error: {ref_file} no encontrado. Ejecuta primero generate_reference.py")
        sys.exit(1)

    # 1. Cargar datos de referencia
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

    # 2. Cargar Modelo SpotNet por CLI (por defecto spotnet_model_v14.pth de 128px)
    # [PRUEBA DE REVISIÓN]: Esta función encapsula la lectura de argumentos y carga del modelo
    model, patch_size, device, model_label, show_interactive = load_spotnet_cli(
        default_model='spotnet_model_v15.pth', base_dir=os.path.dirname(__file__)
    )

    sensor_label = 'S-H' if l == 0 else f'OVWS, l={l}'

    # 3. Construir máscara y rejilla de fase del SLM
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    # 4. Inyección de Aberración de Zernike Crítica (Caso Demostrativo Clave - Reporte 17 y 18)
    # Colisión e Invasión Cruzada Extrema (#2 invadiendo parche #5, #3 invadiendo #6)
    # Demuestra la necesidad estricta de PatchNet frente al colapso del Algoritmo Húngaro (16 rad)
    # y frente al truncamiento de parches estáticos (7.3 rad).
    zernike_modes = [5,6]
    zernike_amps  = [1.5,0.8]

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

    # 5. Propagar al plano de Fourier y aplicar RUIDO CMOS REALISTA
    If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    enable_noise = False  # Activado: Ruido realista de cámara CMOS
    # Ruido estándar de cámara CMOS: Phi=8e6 fot/s, t_exp=2.5 s, sigma_read=25 e-
    if enable_noise: If = apply_detector_noise(If, Phi=5e8, t_exp=1, eta=0.7, sigma_read=30.0, N_FWC=30000.0)

    # 5b. Pre-Tracking Dinámico: selección de método vía CLI (--pretrack [patchnet|hungarian|none])
    pretrack_mode = 'patchnet'  # valor por defecto
    for arg in sys.argv:
        if arg.startswith('--pretrack='):
            pretrack_mode = arg.split('=')[1].lower()
        elif arg == '--no_pretrack':
            pretrack_mode = 'none'

    # También aceptar sintaxis: --pretrack <metodo>
    if '--pretrack' in sys.argv:
        idx_p = sys.argv.index('--pretrack')
        if idx_p + 1 < len(sys.argv) and not sys.argv[idx_p + 1].startswith('--'):
            pretrack_mode = sys.argv[idx_p + 1].lower()

    if pretrack_mode == 'patchnet':
        print("\n[Pre-Tracking] Método activo: PATCHNET (Red Neuronal CNN)")
        dynamic_centers, pred_delta = pretrack_vortex_patchnet(If, ref_centroids)
        max_pretrack_err = np.max(np.linalg.norm(pred_delta, axis=1))
        mean_pretrack_err = np.mean(np.linalg.norm(pred_delta, axis=1))
        print(f"[Pre-Tracking PatchNet] 19 centros dinámicos predichos.")
        print(f"[Pre-Tracking PatchNet] Desplazamiento medio: {mean_pretrack_err:.2f} px | Máximo: {max_pretrack_err:.2f} px\n")
        pretrack_label = 'Centro Pre-Track (PatchNet)'

    elif pretrack_mode == 'hungarian':
        print("\n[Pre-Tracking] Método activo: HÚNGARO (Detección Morfológica + Bipartite Matching)")
        dynamic_centers, candidates, global_tilt = pretrack_vortex_hungarian(If, ref_centroids)
        max_pretrack_err = np.max(np.linalg.norm(dynamic_centers - ref_centroids, axis=1))
        print(f"[Pre-Tracking Húngaro] Tilt global compensado: dy={global_tilt[0]:.2f} px, dx={global_tilt[1]:.2f} px")
        print(f"[Pre-Tracking Húngaro] Candidatos: {len(candidates)} | Centros asignados: {len(dynamic_centers)}")
        print(f"[Pre-Tracking Húngaro] Desplazamiento máximo respecto a referencia: {max_pretrack_err:.2f} px\n")
        pretrack_label = 'Centro Pre-Track (Húngaro)'

    elif pretrack_mode == 'none':
        print("\n[Pre-Tracking] Método activo: NINGUNO (Centros fijos en referencia estática)")
        dynamic_centers = ref_centroids.copy()
        pretrack_label = 'Centro (Sin Pre-Track)'

    else:
        print(f"\n[Aviso] Modo '{pretrack_mode}' no reconocido. Usando 'patchnet' por defecto.")
        dynamic_centers, pred_delta = pretrack_vortex_patchnet(If, ref_centroids)
        pretrack_label = 'Centro Pre-Track (PatchNet)'

    center_y = int(np.mean(ref_centroids[:, 0]))
    center_x = int(np.mean(ref_centroids[:, 1]))
    zoom_radius = int(np.max(np.abs(ref_centroids - [center_y, center_x])) + 150)

    If_disp = np.log(1 + np.maximum(If, 0.0))

    # FIGURA A: Plano de Fourier con ventanas de CoG centradas en dynamic_centers
    fig_fourier_win, ax_win = plt.subplots(figsize=(8, 8))
    ax_win.imshow(If_disp, origin='lower', cmap='gray')
    ax_win.plot(ref_centroids[:, 1], ref_centroids[:, 0], 'r+', markersize=8, mew=1.5, label='Centro Ref (estático)')
    ax_win.plot(dynamic_centers[:, 1], dynamic_centers[:, 0], 'g^', markersize=7, mew=1.5, label=pretrack_label)
    half_win = win
    for i in range(len(dynamic_centers)):
        dc_y, dc_x = dynamic_centers[i]
        rect = mpatches.Rectangle(
            (dc_x - half_win, dc_y - half_win), 2 * half_win, 2 * half_win,
            linewidth=1.2, edgecolor='cyan', facecolor='none', linestyle='--', alpha=0.85
        )
        ax_win.add_patch(rect)
        ax_win.text(dc_x + half_win + 3, dc_y - 3, str(i + 1), color='yellow', fontsize=9, fontweight='bold')
    ax_win.set_xlim(center_x - zoom_radius, center_x + zoom_radius)
    ax_win.set_ylim(center_y - zoom_radius, center_y + zoom_radius)
    ax_win.set_title(f'Plano de Fourier + Pre-Tracking ({pretrack_mode.upper()}) — Ventana CoG ({2*win}x{2*win} px)\n[Rojo=Ref, Verde=Pre-Track, Cyan=Ventana CoG, Amarillo=#SubAp]', fontsize=10, fontweight='bold')
    ax_win.set_xlabel('Columna (px Fourier)'); ax_win.set_ylabel('Fila (px Fourier)')
    ax_win.legend(loc='upper right')

    # FIGURA B: Plano de Fourier con parches de SpotNet centrados en dynamic_centers
    fig_fourier_snet, ax_snet = plt.subplots(figsize=(8, 8))
    ax_snet.imshow(If_disp, origin='lower', cmap='gray')
    ax_snet.plot(ref_centroids[:, 1], ref_centroids[:, 0], 'r+', markersize=8, mew=1.5, label='Centro Ref (estático)')
    ax_snet.plot(dynamic_centers[:, 1], dynamic_centers[:, 0], 'g^', markersize=7, mew=1.5, label=pretrack_label)
    half_snet = patch_size // 2
    for i in range(len(dynamic_centers)):
        dc_y, dc_x = dynamic_centers[i]
        rect = mpatches.Rectangle(
            (dc_x - half_snet, dc_y - half_snet), 2 * half_snet, 2 * half_snet,
            linewidth=1.2, edgecolor='lime', facecolor='none', linestyle='--', alpha=0.85
        )
        ax_snet.add_patch(rect)
        ax_snet.text(dc_x + half_snet + 3, dc_y - 3, str(i + 1), color='yellow', fontsize=9, fontweight='bold')
    ax_snet.set_xlim(center_x - zoom_radius, center_x + zoom_radius)
    ax_snet.set_ylim(center_y - zoom_radius, center_y + zoom_radius)
    ax_snet.set_title(f'Plano de Fourier + Pre-Tracking — Parches SpotNet ({patch_size}x{patch_size} px)\n[Rojo=Ref, Verde=Pre-Track, Verde lime=Parche SpotNet, Amarillo=#SubAp]', fontsize=10, fontweight='bold')
    ax_snet.set_xlabel('Columna (px Fourier)'); ax_snet.set_ylabel('Fila (px Fourier)')
    ax_snet.legend(loc='upper right')

    # 6. Localización de Centroides: CoG vs SpotNet (centrados en dynamic_centers)
    centroids_cog  = locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, win, override_centers=dynamic_centers)
    centroids_snet = locate_spotnet_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, patch_size, model, device, override_centers=dynamic_centers)
    print('Centroides medidos (Ref [row, col]):\n', ref_centroids)
    print('Centroides medidos (CoG [row, col]):\n', centroids_cog)
    print('Centroides medidos (SpotNet [row, col]):\n', centroids_snet)
    # Desplazamientos delta = [row (y), col (x)]
    delta_cog  = centroids_cog - ref_centroids
    delta_snet = centroids_snet - ref_centroids

    # Evaluación de precisión y discrepancia por subapertura
    # Discrepancia euclidiana directa entre las predicciones de CoG y SpotNet en píxeles
    diff_subpix  = np.linalg.norm(centroids_snet - centroids_cog, axis=1)
    disp_cog     = np.linalg.norm(delta_cog, axis=1)
    disp_snet    = np.linalg.norm(delta_snet, axis=1)
    diff_mag     = disp_snet - disp_cog  # Diferencia escalar de magnitud de desplazamiento

    print("\n" + "="*95)
    print(f"{'EVALUACIÓN DE EXACTITUD POR SUBAPERTURA':^95}")
    print("="*95)
    print(f"{'SubAp':<8} | {'Desplaz. CoG (px)':<18} | {'Desplaz. SpotNet (px)':<21} | {'Dif. Desplaz (px)':<18} | {'Discrepancia 2D (px)'}")
    print("-" * 95)
    
    for i in range(len(ref_centroids)):
        dc = disp_cog[i]
        ds = disp_snet[i]
        d_mag = diff_mag[i]
        diff_val = diff_subpix[i]
        print(f"SubAp {i+1:<2} | {dc:<18.4f} | {ds:<21.4f} | {d_mag:<+18.4f} | {diff_val:.4f}")

    print("="*95)
    print(f"Suma Total Absoluta de Dif. Desplazamiento (Σ |Δs|):    {np.sum(np.abs(diff_mag)):.4f} px")
    print(f"Error Absoluto Medio de Desplazamiento (MAE):           {np.mean(np.abs(diff_mag)):.4f} px")
    print(f"RMS de Diferencia de Desplazamiento:                    {np.sqrt(np.mean(diff_mag**2)):.4f} px")
    print(f"Sesgo Medio de Magnitud (|SpotNet| - |CoG|):            {np.mean(diff_mag):+.4f} px")
    print("-" * 95)
    print(f"Discrepancia Euclidiana 2D Promedio (CoG vs {model_label}): {np.mean(diff_subpix):.4f} px")
    print(f"Discrepancia Euclidiana Máxima:                         {np.max(diff_subpix):.4f} px")
    print("="*95 + "\n")

    # Convertir a pendientes de gradiente de fase
    dWdx_cog  = 2.0 * np.pi * delta_cog[:, 1] / Nx_pad
    dWdy_cog  = 2.0 * np.pi * delta_cog[:, 0] / Ny_pad

    dWdx_snet = 2.0 * np.pi * delta_snet[:, 1] / Nx_pad
    dWdy_snet = 2.0 * np.pi * delta_snet[:, 0] / Ny_pad

    # 7. Reconstrucción Modal de Zernike (1..10)
    Xp = cx_list
    Yp = cy_list

    s_meas_cog  = np.concatenate([dWdx_cog, dWdy_cog])
    s_meas_snet = np.concatenate([dWdx_snet, dWdy_snet])
    A = zernike_noll_derivatives(Xp, Yp, Rnorm)    
    
    z_coeff_cog,  _, _, _ = np.linalg.lstsq(A, s_meas_cog, rcond=None)
    z_coeff_snet, _, _, _ = np.linalg.lstsq(A, s_meas_snet, rcond=None)

    print("\n" + "="*60)
    print("COEFICIENTES ZERNIKE ESTIMADOS (rad):")
    print(f"{'Modo':<6} {'Inyectado (Teórico)':<20} {'CoG':<15} {model_label:<15}")
    print("-" * 60)
    for m in range(1, 11):
        teorico = 0.0
        for k, mode_k in enumerate(zernike_modes):
            if mode_k == m:
                teorico = zernike_amps[k] * 2.0 * np.pi
        print(f"Z{m:<5} {teorico:<20.4f} {z_coeff_cog[m-1]:<15.4f} {z_coeff_snet[m-1]:<15.4f}")
    print("="*60 + "\n")

    # 8. Reconstrucción de la superficie de fase
    xr = np.linspace(-Rnorm, Rnorm, 200)
    yr = np.linspace(-Rnorm, Rnorm, 200)
    xr_grid, yr_grid = np.meshgrid(xr, yr)
    rhor = np.sqrt(xr_grid**2 + yr_grid**2) / Rnorm
    thetar = np.arctan2(yr_grid, xr_grid)

    Zgrid = zernike_noll_basis(rhor, thetar)
    
    Wrec_cog  = np.sum(Zgrid * z_coeff_cog.reshape(1, 1, 10), axis=2)
    Wrec_snet = np.sum(Zgrid * z_coeff_snet.reshape(1, 1, 10), axis=2)
    Wrec_cog[rhor > 1]  = np.nan
    Wrec_snet[rhor > 1] = np.nan

    # Fase de entrada teórica
    phi_in = np.zeros(rhor.shape, dtype=float)
    for k in range(len(zernike_modes)):
        phi_in += zernike_amps[k] * Zgrid[..., zernike_modes[k] - 1]
    phi_in *= 2.0 * np.pi
    phi_in[rhor > 1] = np.nan

    # Normalización únicamente para visualización gráfica (0 a 2*pi)
    def normalize_phase(phi):
        p_clean = phi - np.nanmin(phi)
        return 2.0 * np.pi * p_clean / np.nanmax(p_clean)

    phi_in_n   = normalize_phase(phi_in)
    phi_cog_n  = normalize_phase(Wrec_cog)
    phi_snet_n = normalize_phase(Wrec_snet)

    # Errores residuales para visualización
    res_cog  = np.abs(phi_in_n - phi_cog_n)
    res_snet = np.abs(phi_in_n - phi_snet_n)

    # Cálculo riguroso del Error de Frente de Onda RMS (Eqs. 9-10 Korzeniewska et al. 2026)
    mask_pupil = rhor <= 1.0
    rmse_cog,  _, _ = rms_phase_error(phi_in, Wrec_cog,  mask=mask_pupil, remove_piston=True)
    rmse_snet, _, _ = rms_phase_error(phi_in, Wrec_snet, mask=mask_pupil, remove_piston=True)

    print("="*60)
    print("CALIDAD GLOBAL DE RECONSTRUCCIÓN (RMS DE FRENTE DE ONDA):")
    print(f"RMSE Fase Reconstruida (CoG):     {rmse_cog:.4f} rad  ({rmse_cog / (2.0 * np.pi):.4f} waves)")
    print(f"RMSE Fase Reconstruida (SpotNet): {rmse_snet:.4f} rad  ({rmse_snet / (2.0 * np.pi):.4f} waves)")
    if rmse_cog > 0:
        mejora_pct = (1.0 - rmse_snet / rmse_cog) * 100.0
        print(f"Reducción de error SpotNet vs CoG: {mejora_pct:.2f}%")
    print("="*60 + "\n")

    # ==================== FIGURA 1: LOCALIZACIÓN Y DESPLAZAMIENTOS ====================
    fig1 = plt.figure(figsize=(14, 6))
    
    # Calcular centro y rango de los spots para hacer zoom visual
    center_y = int(np.mean(ref_centroids[:, 0]))
    center_x = int(np.mean(ref_centroids[:, 1]))
    zoom_radius = int(np.max(np.abs(ref_centroids - [center_y, center_x])) + 150)

    # Factor de escala visual para hacer las flechas claramente visibles sobre los anillos
    quiver_scale = 5.0
    # Factor de escala 1.0 para representar el desplazamiento real 1:1 en pixeles
    quiver_scale = 1.0

    plt.subplot(1, 2, 1)
    plt.imshow(If_disp, origin='lower', cmap='gray')
    plt.quiver(ref_centroids[:, 1], ref_centroids[:, 0], delta_cog[:, 1] * quiver_scale, delta_cog[:, 0] * quiver_scale, 
               color='yellow', angles='xy', scale_units='xy', scale=1, width=0.005, label=f'Desplazamientos CoG (x{quiver_scale:.0f})')
    plt.plot(ref_centroids[:, 1], ref_centroids[:, 0], 'r+', markersize=8, mew=1.5, label='Centroides Ref')
    for i in range(len(ref_centroids)):
        plt.text(ref_centroids[i, 1] + 8, ref_centroids[i, 0] + 8, str(i + 1), color='cyan', fontsize=9, fontweight='bold')
    plt.xlim(center_x - zoom_radius, center_x + zoom_radius)
    plt.ylim(center_y - zoom_radius, center_y + zoom_radius)
    plt.title(f'Desplazamientos CoG Tradicional ({sensor_label})')
    plt.xlabel('Columna (px Fourier)'); plt.ylabel('Fila (px Fourier)')
    plt.legend(loc='upper right')

    plt.subplot(1, 2, 2)
    plt.imshow(If_disp, origin='lower', cmap='gray')
    plt.quiver(ref_centroids[:, 1], ref_centroids[:, 0], delta_snet[:, 1] * quiver_scale, delta_snet[:, 0] * quiver_scale, 
               color='cyan', angles='xy', scale_units='xy', scale=1, width=0.005, label=f'Desplazamientos {model_label} (x{quiver_scale:.0f})')
    plt.plot(ref_centroids[:, 1], ref_centroids[:, 0], 'r+', markersize=8, mew=1.5, label='Centroides Ref')
    for i in range(len(ref_centroids)):
        plt.text(ref_centroids[i, 1] + 8, ref_centroids[i, 0] + 8, str(i + 1), color='yellow', fontsize=9, fontweight='bold')
    plt.xlim(center_x - zoom_radius, center_x + zoom_radius)
    plt.ylim(center_y - zoom_radius, center_y + zoom_radius)
    plt.title(f'Desplazamientos {model_label} ({sensor_label})')
    plt.xlabel('Columna (px Fourier)'); plt.ylabel('Fila (px Fourier)')
    plt.legend(loc='upper right')

    plt.tight_layout()

    # ==================== FIGURA 2: COMPARACIÓN DE RECONSTRUCCIÓN ====================
    fig2, axs2 = plt.subplots(2, 3, figsize=(15, 9))
    
    # Fila 1: Mapas de fase
    im0 = axs2[0, 0].imshow(phi_in_n, extent=[-1, 1, -1, 1], origin='lower', cmap='hsv')
    axs2[0, 0].set_title('1. Fase de Entrada Teórica (Inyectada)', fontweight='bold')
    plt.colorbar(im0, ax=axs2[0, 0], fraction=0.046, pad=0.04)

    im1 = axs2[0, 1].imshow(phi_cog_n, extent=[-1, 1, -1, 1], origin='lower', cmap='hsv')
    axs2[0, 1].set_title(f'2. Reconstrucción CoG\n(RMSE = {rmse_cog:.4f} rad)', fontweight='bold')
    plt.colorbar(im1, ax=axs2[0, 1], fraction=0.046, pad=0.04)

    im2 = axs2[0, 2].imshow(phi_snet_n, extent=[-1, 1, -1, 1], origin='lower', cmap='hsv')
    axs2[0, 2].set_title(f'3. Reconstrucción {model_label}\n(RMSE = {rmse_snet:.4f} rad)', fontweight='bold')
    plt.colorbar(im2, ax=axs2[0, 2], fraction=0.046, pad=0.04)

    # Fila 2: Gradientes y Residuales
    axs2[1, 0].quiver(cx_list, cy_list, dWdx_snet, dWdy_snet, color='teal', label=f'Gradientes {model_label}')
    axs2[1, 0].quiver(cx_list, cy_list, dWdx_cog, dWdy_cog, color='orange', alpha=0.6, label='Gradientes CoG')
    scale_grad = 0.5
    axs2[1, 0].quiver(cx_list, cy_list, dWdx_snet, dWdy_snet, color='teal', scale=scale_grad, scale_units='xy', angles='xy', label=f'Gradientes {model_label}')
    axs2[1, 0].quiver(cx_list, cy_list, dWdx_cog, dWdy_cog, color='orange', alpha=0.6, scale=scale_grad, scale_units='xy', angles='xy', label='Gradientes CoG')
    axs2[1, 0].set_aspect('equal')
    axs2[1, 0].set_title('Campo de Gradientes (SLM)', fontweight='bold')
    axs2[1, 0].set_xlabel('x (px SLM)'); axs2[1, 0].set_ylabel('y (px SLM)')
    axs2[1, 0].grid(True, linestyle='--', alpha=0.5)
    axs2[1, 0].legend(loc='upper right', fontsize=8)

    im4 = axs2[1, 1].imshow(res_cog / (2*np.pi), extent=[-1, 1, -1, 1], origin='lower', cmap='jet', vmin=0, vmax=1)
    axs2[1, 1].set_title(f'Residual CoG |In - CoG|\n(Max = {np.nanmax(res_cog):.3f} rad)', fontweight='bold')
    plt.colorbar(im4, ax=axs2[1, 1], fraction=0.046, pad=0.04)

    im5 = axs2[1, 2].imshow(res_snet / (2*np.pi), extent=[-1, 1, -1, 1], origin='lower', cmap='jet', vmin=0, vmax=1)
    axs2[1, 2].set_title(f'Residual {model_label} |In - Red|\n(Max = {np.nanmax(res_snet):.3f} rad)', fontweight='bold')
    plt.colorbar(im5, ax=axs2[1, 2], fraction=0.046, pad=0.04)

    plt.suptitle(f'Comparación de Reconstrucción de Frente de Onda: CoG vs {model_label}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    # ==================== FIGURAS 3A y 3B: GALERÍA DE PARCHES ROI EN 2 VENTANAS ====================
    # Ventana 1: Subaperturas 1 a 10 (2 filas x 5 columnas)
    # Ventana 2: Subaperturas 11 a 19 (2 filas x 5 columnas)
    half_patch = patch_size // 2

    # Coordenadas reales teóricas calculadas analíticamente con derivadas cartesianas exactas
    z_injected_rad = np.zeros(10, dtype=float)
    for k, mode_k in enumerate(zernike_modes):
        if 1 <= mode_k <= 10:
            z_injected_rad[mode_k - 1] = zernike_amps[k] * 2.0 * np.pi

    A_cart = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)
    s_true = A_cart @ z_injected_rad
    delta_col_true = s_true[:len(cx_list)] * Nx_pad / (2.0 * np.pi)
    delta_row_true = s_true[len(cx_list):] * Ny_pad / (2.0 * np.pi)
    centroids_true = ref_centroids + np.column_stack([delta_row_true, delta_col_true])

    # Función auxiliar para graficar un lote de parches
    def plot_roi_batch(subap_indices, title_suffix):
        fig, axs = plt.subplots(2, 5, figsize=(16, 7.5))
        axs_flat = axs.flatten()

        for idx_plot, i in enumerate(subap_indices):
            ax = axs_flat[idx_plot]
            
            # Centro del parche: si hay pre-tracking activo (patchnet o hungarian), se centra en dynamic_centers;
            # si es 'none', se centra en la referencia estática nominal original.
            if pretrack_mode != 'none':
                cy_box = int(np.round(dynamic_centers[i, 0]))
                cx_box = int(np.round(dynamic_centers[i, 1]))
            else:
                cx_box = int(np.round(ax_list[i] * Nx_pad) + Nx_pad // 2)
                cy_box = int(np.round(ay_list[i] * Ny_pad) + Ny_pad // 2)

            r0 = cy_box - half_patch
            r1 = cy_box + half_patch
            c0 = cx_box - half_patch
            c1 = cx_box + half_patch

            # Extraer parche de intensidad
            patch = If[r0:r1, c0:c1].copy()
            if np.max(patch) > 0:
                patch = patch / np.max(patch)

            # Coordenadas locales dentro de la ventana de parche [0, patch_size]
            ref_loc  = [ref_centroids[i, 0] - r0,  ref_centroids[i, 1] - c0]
            true_loc = [centroids_true[i, 0] - r0, centroids_true[i, 1] - c0]
            cog_loc  = [centroids_cog[i, 0] - r0,  centroids_cog[i, 1] - c0]
            snet_loc = [centroids_snet[i, 0] - r0, centroids_snet[i, 1] - c0]

            ax.imshow(patch, origin='lower', cmap='gray', extent=[0, patch_size, 0, patch_size])
            
            # Marcadores con alta visibilidad
            ax.plot(ref_loc[1],  ref_loc[0],  'w+', markersize=12, mew=2.2, label='Ref (Limpio)' if idx_plot == 0 else "")
            ax.plot(true_loc[1], true_loc[0], 's', markerfacecolor='none', markeredgecolor='#00FF66', markersize=13, mew=2.2, label='Real (Teórico)' if idx_plot == 0 else "")
            ax.plot(cog_loc[1],  cog_loc[0],  'y^', markersize=8, mew=1.8, label='CoG' if idx_plot == 0 else "")
            ax.plot(snet_loc[1], snet_loc[0], 'cx', markersize=9, mew=2.2, label=model_label if idx_plot == 0 else "")

            diff_i = diff_subpix[i]
            ax.set_title(f"SubAp {i+1}  (Δ={diff_i:.2f} px)", fontsize=11, fontweight='bold',
                         color='darkred' if diff_i > 0.15 else 'darkgreen')
            ax.set_xticks([]); ax.set_yticks([])

        # Ocultar subplots vacíos si los hay
        for k in range(len(subap_indices), len(axs_flat)):
            axs_flat[k].axis('off')

        fig.legend(loc='lower right', bbox_to_anchor=(0.95, 0.05), fontsize=11, frameon=True)
        plt.suptitle(f'Parches ROI 1:1 ({patch_size}x{patch_size} px) [{pretrack_mode.upper()}] - CoG vs {model_label} [{title_suffix}]', 
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    # Crear las dos figuras
    fig3a = plot_roi_batch(range(0, 10), "Subaperturas 1 a 10")
    fig3b = plot_roi_batch(range(10, 19), "Subaperturas 11 a 19")

    # Guardar gráficos comparativos
    output_disp_img = os.path.join(os.path.dirname(__file__), 'comparacion_desplazamientos_cog_vs_spotnet.png')
    fig1.savefig(output_disp_img, bbox_inches='tight', dpi=300)
    print(f"Gráfico de desplazamientos guardado en: '{output_disp_img}'")

    output_cmp_img = os.path.join(os.path.dirname(__file__), 'comparacion_reconstruccion_cog_vs_spotnet.png')
    fig2.savefig(output_cmp_img, bbox_inches='tight', dpi=300)
    print(f"Gráfico de reconstrucción guardado en:   '{output_cmp_img}'")

    output_roi1_img = os.path.join(os.path.dirname(__file__), 'comparacion_parches_roi_parte1.png')
    fig3a.savefig(output_roi1_img, bbox_inches='tight', dpi=300)
    print(f"Gráfico de parches ROI (1-10) guardado en:  '{output_roi1_img}'")

    output_roi2_img = os.path.join(os.path.dirname(__file__), 'comparacion_parches_roi_parte2.png')
    fig3b.savefig(output_roi2_img, bbox_inches='tight', dpi=300)
    print(f"Gráfico de parches ROI (11-19) guardado en: '{output_roi2_img}'")

    output_win_img = os.path.join(os.path.dirname(__file__), 'plano_fourier_ventanas_cog_win.png')
    fig_fourier_win.savefig(output_win_img, bbox_inches='tight', dpi=300)
    print(f"Gráfico de Ventanas CoG (win) guardado en:      '{output_win_img}'")

    output_snet_img = os.path.join(os.path.dirname(__file__), 'plano_fourier_parches_spotnet_128.png')
    fig_fourier_snet.savefig(output_snet_img, bbox_inches='tight', dpi=300)
    print(f"Gráfico de Parches SpotNet (128x128) guardado en: '{output_snet_img}'")

    if '--show' in sys.argv:
        # Maximizar ventanas si el backend lo soporta
        try:
            for f in [fig_fourier_win, fig_fourier_snet, fig1, fig2, fig3a, fig3b]:
                manager = f.canvas.manager
                manager.window.showMaximized()
        except Exception:
            pass
        plt.show()


if __name__ == '__main__':
    main()
