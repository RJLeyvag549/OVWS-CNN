"""
simulate_measurement.py
Load reference data, inject a test Zernike aberration, simulate spot displacements,
and reconstruct the wavefront using a 10-mode Zernike (Noll) fit.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.zernike_noll import zernike_noll_single_mode, zernike_noll_basis, zernike_noll_derivatives, zernike_noll_derivatives_cartesian

def main():
    ref_file = os.path.join(os.path.dirname(__file__), 'ref_data.npz')
    if not os.path.exists(ref_file):
        print(f"Error: {ref_file} no encontrado. Ejecuta primero generate_reference.py")
        sys.exit(1)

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
    total_w = float(data['total_w']); total_h = float(data['total_h'])
    pad_factor = float(data['pad_factor'])
    win = int(data['win'])

    sensor_label = 'S-H' if l == 0 else f'OVWS, l={l}'

    # Rebuild canvas
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    # Inject test Zernike aberration
    # Combinación con fuerte Coma (Z7, Z8) y Astigmatismo (Z5, Z6) para deformar el vórtice en media luna
    zernike_modes = [5,6]
    zernike_amps  = [1.5,0.8]

    Rnorm = total_w / 2.0
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Cálculo exacto de Ground Truth (Teórico analítico)
    A_cart = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)
    z_vector = np.zeros(10, dtype=np.float64)
    for m, a in zip(zernike_modes, zernike_amps):
        z_vector[m - 1] = a
    
    Ny_pad_calc = int(Nsq * pad_factor)
    Nx_pad_calc = int(Nsq * pad_factor)
    Npup = len(cx_list)
    s_true = A_cart @ (z_vector * 2.0 * np.pi)
    delta_col_true = s_true[:Npup] * Nx_pad_calc / (2.0 * np.pi)
    delta_row_true = s_true[Npup:] * Ny_pad_calc / (2.0 * np.pi)
    centroids_true = ref_centroids + np.column_stack([delta_row_true, delta_col_true])

    Zab = np.zeros(rho.shape, dtype=float)
    for k in range(len(zernike_modes)):
        Zab += zernike_amps[k] * zernike_noll_single_mode(rho, theta, zernike_modes[k])
    Zab[rho > 1] = 0

    phi_ab = 2.0 * np.pi * Zab

    phase_total[mask_total] += phi_ab[mask_total]
    phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
    Uin = mask_total * np.exp(1j * phase_wrapped)

    plt.figure(figsize=(7, 6))
    plt.imshow((phase_wrapped / (2 * np.pi) * 255).astype(np.uint8), origin='lower', cmap='gray')
    plt.title(f'Fase en el SLM (con Zernike, {sensor_label})')
    plt.colorbar()

    # Propagate to Fourier plane
    If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    plt.figure(figsize=(7, 6))
    plt.imshow(np.log(1 + If), origin='lower', cmap='gray')
    plt.title(f'Plano de Fourier (con Zernike, {sensor_label})')
    plt.colorbar()

    meas_centroids = locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, win)
    print('Centroides medidos (meas_centroids [row, col]):\n', meas_centroids)

    # Centroides medidos superpuestos al plano de Fourier (equiv. MATLAB)
    plt.figure(figsize=(7, 6))
    plt.imshow(np.log(1 + If), origin='lower', cmap='gray')
    for i in range(len(meas_centroids)):
        plt.plot(meas_centroids[i, 1], meas_centroids[i, 0], 'o',
                 markerfacecolor='none', markeredgecolor='r', markersize=8)
        plt.text(meas_centroids[i, 1] + 5, meas_centroids[i, 0],
                 str(i + 1), color='yellow')
    plt.title(f'Centroides medidos ({sensor_label})')
    plt.colorbar()


    # Displacements
    delta = meas_centroids - ref_centroids  # [row, col]

    plt.figure(figsize=(7, 6))
    plt.imshow(np.log(1 + If), origin='lower', cmap='gray')
    plt.quiver(ref_centroids[:, 1], ref_centroids[:, 0], delta[:, 1], delta[:, 0], color='r', angles='xy', scale_units='xy', scale=1)
    plt.title(f'Desplazamientos de spots (con Zernike, {sensor_label})')
    plt.colorbar()

    # Save measurement data
    meas_file = os.path.join(os.path.dirname(__file__), 'measure_data.npz')
    np.savez(meas_file, meas_centroids=meas_centroids, delta=delta, zernike_modes=zernike_modes, zernike_amps=zernike_amps)

    # Convert displacements to phase gradient slopes
    delta_x_pix = delta[:, 1]
    delta_y_pix = delta[:, 0]

    dWdx = 2.0 * np.pi * delta_x_pix / Nx_pad
    dWdy = 2.0 * np.pi * delta_y_pix / Ny_pad

    print('dphi/dx (rad/px) por subapertura:\n', dWdx)
    print('dphi/dy (rad/px) por subapertura:\n', dWdy)

    # Gradient field plot
    plt.figure(figsize=(7, 6))
    plt.quiver(cx_list, cy_list, dWdx, dWdy, color='r', angles='xy', scale_units='xy', scale=None)
    
    # Añadir margen amplio en los ejes para que las flechas perimetrales no se corten
    lim_max = max(np.max(np.abs(cx_list)), np.max(np.abs(cy_list))) * 1.30
    plt.xlim(-lim_max, lim_max)
    plt.ylim(-lim_max, lim_max)
    plt.gca().set_aspect('equal')
    plt.xlabel('x (pixeles SLM)')
    plt.ylabel('y (pixeles SLM)')
    plt.title('Campo de gradientes del frente de onda')
    plt.grid(True)

    # Modal reconstruction
    Xp = cx_list
    Yp = cy_list

    s_meas = np.concatenate([dWdx, dWdy])
    A = zernike_noll_derivatives(Xp, Yp, Rnorm)

    z_coeff, _, _, _ = np.linalg.lstsq(A, s_meas, rcond=None)
    print('Coeficientes Zernike Noll 1..10 (rad):\n', z_coeff)

    # Reconstruction grid
    xr = np.linspace(-Rnorm, Rnorm, 200)
    yr = np.linspace(-Rnorm, Rnorm, 200)
    xr_grid, yr_grid = np.meshgrid(xr, yr)
    rhor = np.sqrt(xr_grid**2 + yr_grid**2) / Rnorm
    thetar = np.arctan2(yr_grid, xr_grid)

    Zgrid = zernike_noll_basis(rhor, thetar)
    Wrec = np.sum(Zgrid * z_coeff.reshape(1, 1, 10), axis=2)
    Wrec[rhor > 1] = np.nan

    plt.figure(figsize=(7, 6))
    plt.imshow(Wrec, extent=[-1, 1, -1, 1], origin='lower', cmap='jet')
    plt.title('Frente de onda reconstruido con Zernike Noll 1..10 (fase, rad)')
    plt.xlabel('x (pupila norm.)')
    plt.ylabel('y (pupila norm.)')
    plt.colorbar()

    # Compare input vs reconstructed
    phi_in = np.zeros(rhor.shape, dtype=float)
    for k in range(len(zernike_modes)):
        phi_in += zernike_amps[k] * Zgrid[..., zernike_modes[k] - 1]
    phi_in *= 2.0 * np.pi
    phi_in[rhor > 1] = np.nan

    phi_rec = Wrec.copy()

    phi_in_n = phi_in - np.nanmin(phi_in)
    phi_in_n = 2.0 * np.pi * phi_in_n / np.nanmax(phi_in_n)

    phi_rec_n = phi_rec - np.nanmin(phi_rec)
    phi_rec_n = 2.0 * np.pi * phi_rec_n / np.nanmax(phi_rec_n)

    phi_res = np.abs(phi_in_n - phi_rec_n)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(phi_in_n, extent=[-1, 1, -1, 1], origin='lower', cmap='hsv')
    plt.title('Fase de entrada')
    plt.colorbar()

    plt.subplot(1, 3, 2)
    plt.imshow(phi_rec_n, extent=[-1, 1, -1, 1], origin='lower', cmap='hsv')
    plt.title('Fase reconstruida')
    plt.colorbar()

    plt.subplot(1, 3, 3)
    plt.imshow(phi_res, extent=[-1, 1, -1, 1], origin='lower', cmap='jet', vmin=0, vmax=2*np.pi)
    plt.title('Fase residual |in - rec|')
    plt.colorbar()

    plt.tight_layout()

    # Visualización detallada de Parches ROI 1:1 de los 19 spots con solo CoG
    patch_size = 128
    half_patch = patch_size // 2

    def plot_roi_batch(subap_indices, title_suffix):
        fig, axs = plt.subplots(2, 5, figsize=(15, 6))
        axs_flat = axs.ravel()
        
        for idx_plot, i in enumerate(subap_indices):
            ax = axs_flat[idx_plot]
            cx_exp = int(ref_centroids[i, 1])
            cy_exp = int(ref_centroids[i, 0])

            r0 = max(0, cy_exp - half_patch)
            r1 = min(Ny_pad, cy_exp + half_patch)
            c0 = max(0, cx_exp - half_patch)
            c1 = min(Nx_pad, cx_exp + half_patch)

            patch = If[r0:r1, c0:c1].copy()
            if np.max(patch) > 0:
                patch = patch / np.max(patch)

            # Coordenadas locales dentro del parche
            ref_loc  = [ref_centroids[i, 0] - r0,  ref_centroids[i, 1] - c0]
            true_loc = [centroids_true[i, 0] - r0, centroids_true[i, 1] - c0]
            cog_loc  = [meas_centroids[i, 0] - r0, meas_centroids[i, 1] - c0]

            ax.imshow(patch, origin='lower', cmap='gray', extent=[0, patch_size, 0, patch_size])
            ax.plot(ref_loc[1],  ref_loc[0],  'w+', markersize=12, mew=2.0, label='Ref (Limpio)' if idx_plot == 0 else "")
            ax.plot(true_loc[1], true_loc[0], 's', markerfacecolor='none', markeredgecolor='#00FF66', markersize=12, mew=2.2, label='Real (Teórico GT)' if idx_plot == 0 else "")
            ax.plot(cog_loc[1],  cog_loc[0],  'y^', markersize=9, mew=2.0, label='CoG (Centroide)' if idx_plot == 0 else "")

            # Error de CoG respecto al Ground Truth real
            err_cog = np.linalg.norm(meas_centroids[i] - centroids_true[i])
            ax.set_title(f"SubAp {i+1} (Err={err_cog:.2f} px)", fontsize=10, fontweight='bold',
                         color='darkred' if err_cog > 1.5 else 'darkblue')
            ax.set_xticks([]); ax.set_yticks([])

        for k in range(len(subap_indices), len(axs_flat)):
            axs_flat[k].axis('off')

        fig.legend(loc='lower right', bbox_to_anchor=(0.95, 0.08), fontsize=11, frameon=True)
        plt.suptitle(f'Parches ROI 1:1 ({patch_size}x{patch_size} px) - Detección CoG [{title_suffix}]', fontsize=13, fontweight='bold')
        plt.tight_layout()
        return fig

    fig_roi1 = plot_roi_batch(range(0, 10), "Subaperturas 1 a 10")
    fig_roi2 = plot_roi_batch(range(10, 19), "Subaperturas 11 a 19")

    # Guardar las figuras ROI
    roi1_path = os.path.join(os.path.dirname(__file__), 'roi_parches_cog_parte1.png')
    roi2_path = os.path.join(os.path.dirname(__file__), 'roi_parches_cog_parte2.png')
    fig_roi1.savefig(roi1_path, bbox_inches='tight', dpi=300)
    fig_roi2.savefig(roi2_path, bbox_inches='tight', dpi=300)
    print(f"Parches ROI guardados en: '{roi1_path}' y '{roi2_path}'")

    if '--show' in sys.argv:
        plt.show()
    else:
        plt.close('all')

if __name__ == '__main__':
    main()
