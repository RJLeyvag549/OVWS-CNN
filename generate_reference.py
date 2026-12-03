"""
generate_reference.py
Generate the 19-subaperture hexagonal S-H hologram, simulate its Fourier-plane spot pattern,
locate reference spot centroids, and save data to ref_data.npz.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from functions.hexagonal_pupil_centers import hexagonal_pupil_centers
from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids

def main():
    # Parameters
    Nx = 1920          # SLM horizontal resolution [px]
    Ny = 1080          # SLM vertical resolution [px]
    Nsq = min(Nx, Ny)  # Square working canvas side

    px = Nsq
    py = Nsq

    nx = 10            # base grating groove count, x
    ny = 0             # base grating groove count, y
    s = 0.2            # grating scaling parameter (matches MATLAB s = 0.2)
    l = 1              # 0 for S-H, 1 for OVWS

    pad_factor = 4     # zero-padding factor
    win = 64          # centroid search window half-width

    # Build canvas
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)

    cx_list, cy_list, idx_central, R, total_w, total_h = hexagonal_pupil_centers(Nsq)

    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    phase_wrapped = np.mod(phase_total, 2 * np.pi)
    Uin = mask_total * np.exp(1j * phase_wrapped)
    
    sensor_label = 'S-H' if l == 0 else f'OVWS, l={l}'

    # Show hologram phase pattern (square working canvas)
    slm_pattern = mask_total * phase_wrapped

    plt.figure(figsize=(7, 6))
    plt.imshow(slm_pattern, extent=[x[0], x[-1], y[0], y[-1]], origin='lower', cmap='gray', vmin=0, vmax=2*np.pi)
    for i in range(len(cx_list)):
        color = 'cyan' if i == idx_central else 'red'
        plt.text(cx_list[i], cy_list[i], str(i + 1), color=color, ha='center', va='center', fontweight='bold')
    plt.title(f'Holograma {sensor_label} -- lienzo cuadrado (fase 0-2π)')
    plt.xlabel('x [px]')
    plt.ylabel('y [px]')
    plt.colorbar()

    # Rectangular SLM mask
    slm_full = np.zeros((Ny, Nx), dtype=float)
    x0 = (Nx - Nsq) // 2
    y0 = (Ny - Nsq) // 2
    slm_full[y0:y0+Nsq, x0:x0+Nsq] = slm_pattern

    plt.figure(figsize=(8, 5))
    plt.imshow(slm_full, origin='lower', cmap='gray', vmin=0, vmax=2*np.pi)
    plt.title(f'Mascara completa para el SLM ({Nx}x{Ny}, {sensor_label})')
    plt.xlabel('x [px, panel completo]')
    plt.ylabel('y [px, panel completo]')
    plt.colorbar()

    # Propagate to Fourier plane
    If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    plt.figure(figsize=(7, 6))
    plt.imshow(np.log(1 + If), origin='lower', cmap='gray')
    plt.title(f'Plano de Fourier (referencia, {sensor_label})')
    plt.colorbar()

    # Diagnostic plot
    i_check = idx_central
    cx_exp = int(np.round(ax_list[i_check] * Nx_pad) + Nx_pad // 2)
    cy_exp = int(np.round(ay_list[i_check] * Ny_pad) + Ny_pad // 2)
    zoom_win = win * 6
    zx1 = max(0, cx_exp - zoom_win)
    zx2 = min(Nx_pad - 1, cx_exp + zoom_win)
    zy1 = max(0, cy_exp - zoom_win)
    zy2 = min(Ny_pad - 1, cy_exp + zoom_win)

    plt.figure(figsize=(7, 6))
    plt.imshow(np.log(1 + If[zy1:zy2+1, zx1:zx2+1]), extent=[zx1, zx2, zy1, zy2], origin='lower', cmap='gray')
    rect = plt.Rectangle((cx_exp - win, cy_exp - win), 2 * win, 2 * win, edgecolor='r', facecolor='none', linewidth=1.5)
    plt.gca().add_patch(rect)
    plt.title(f'Diagnostico: ventana win={win} sobre subapertura {i_check + 1} ({sensor_label})')
    plt.xlabel('columna [px, plano de Fourier]')
    plt.ylabel('fila [px, plano de Fourier]')
    plt.colorbar()

    # Locate reference centroids
    ref_centroids = locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, win)

    plt.figure(figsize=(7, 6))
    plt.imshow(np.log(1 + If), origin='lower', cmap='gray')
    for i in range(len(ref_centroids)):
        plt.plot(ref_centroids[i, 1], ref_centroids[i, 0], 'o', markerfacecolor='none', markeredgecolor='r', markersize=8)
        plt.text(ref_centroids[i, 1] + 5, ref_centroids[i, 0], str(i + 1), color='yellow')
    plt.title(f'Centroides de referencia ({sensor_label})')

    # Save to ref_data.npz
    out_file = os.path.join(os.path.dirname(__file__), 'ref_data.npz')
    np.savez(
        out_file,
        ref_centroids=ref_centroids,
        ax_list=ax_list, ay_list=ay_list,
        cx_list=cx_list, cy_list=cy_list, idx_central=idx_central,
        Nx=Nx, Ny=Ny, Nsq=Nsq, px=px, py=py,
        nx=nx, ny=ny, s=s, l=l,
        R=R, total_w=total_w, total_h=total_h,
        pad_factor=pad_factor, win=win, Nx_pad=Nx_pad, Ny_pad=Ny_pad
    )
    print(f"Referencia guardada en {out_file}")
    plt.show()

if __name__ == '__main__':
    main()
