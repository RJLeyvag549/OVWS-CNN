import numpy as np
import matplotlib.pyplot as plt

from functions.hexagonal_pupil_centers import hexagonal_pupil_centers
from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.apply_detector_noise import apply_detector_noise

def main():
    Nsq = 1080
    px = Nsq
    py = Nsq
    nx = 10
    ny = 0
    s = 0.2
    pad_factor = 4

    Phi = 5e6
    t_exp = 2.5
    eta = 0.7
    sigma_read = 30.0
    N_FWC = 30000.0

    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)
    cx_list, cy_list, idx_central, R, total_w, total_h = hexagonal_pupil_centers(Nsq)

    # Caso 1: Shack-Hartmann convencional (l = 0)
    phase0, mask0, ax0, ay0 = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l=0
    )
    Uin0 = mask0 * np.exp(1j * np.mod(phase0, 2.0 * np.pi))
    If0, Nx_pad, Ny_pad = propagate_fourier_plane(Uin0, pad_factor)
    noisy0 = apply_detector_noise(If0, Phi, t_exp, eta, sigma_read, N_FWC)

    # Caso 2: Sensor de vórtice óptico OVWS (l = 1)
    phase1, mask1, ax1, ay1 = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l=1
    )
    Uin1 = mask1 * np.exp(1j * np.mod(phase1, 2.0 * np.pi))
    If1, _, _ = propagate_fourier_plane(Uin1, pad_factor)
    noisy1 = apply_detector_noise(If1, Phi, t_exp, eta, sigma_read, N_FWC)

    # Ventana de zoom central (zoom 2.5x)
    Ny_full, Nx_full = If0.shape
    cx = Nx_full / 2.0
    cy = Ny_full / 2.0
    zoom_factor = 2.5
    half_w_x = Nx_full / (2.0 * zoom_factor)
    half_w_y = Ny_full / (2.0 * zoom_factor)
    xlim_zoom = [cx - half_w_x, cx + half_w_x]
    ylim_zoom = [cy - half_w_y, cy + half_w_y]

    fig, axs = plt.subplots(2, 2, figsize=(10, 10))

    # S-H Ideal
    im0 = axs[0, 0].imshow(np.log1p(If0), cmap='gray', origin='lower')
    axs[0, 0].set_title('S-H (l=0) -- ideal, sin ruido')
    axs[0, 0].set_xlim(xlim_zoom)
    axs[0, 0].set_ylim(ylim_zoom)

    # S-H Con Ruido
    im1 = axs[0, 1].imshow(noisy0, cmap='gray', origin='lower')
    axs[0, 1].set_title(f'S-H (l=0) -- con ruido (t_exp={t_exp}s)')
    axs[0, 1].set_xlim(xlim_zoom)
    axs[0, 1].set_ylim(ylim_zoom)
    fig.colorbar(im1, ax=axs[0, 1], fraction=0.046, pad=0.04)

    # OVWS Ideal
    im2 = axs[1, 0].imshow(np.log1p(If1), cmap='gray', origin='lower')
    axs[1, 0].set_title('OVWS (l=1) -- ideal, sin ruido')
    axs[1, 0].set_xlim(xlim_zoom)
    axs[1, 0].set_ylim(ylim_zoom)

    # OVWS Con Ruido
    im3 = axs[1, 1].imshow(noisy1, cmap='gray', origin='lower')
    axs[1, 1].set_title(f'OVWS (l=1) -- con ruido (t_exp={t_exp}s)')
    axs[1, 1].set_xlim(xlim_zoom)
    axs[1, 1].set_ylim(ylim_zoom)
    fig.colorbar(im3, ax=axs[1, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
