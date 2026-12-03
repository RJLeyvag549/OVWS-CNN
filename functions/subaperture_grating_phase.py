import numpy as np

def subaperture_grating_phase(X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l=0):
    """
    Blazed-grating (+ optional vortex) phase mask.

    Returns:
        phase_total (np.ndarray): Ny x Nx unwrapped phase map.
        mask_total (np.ndarray): Ny x Nx boolean mask inside subapertures.
        ax_list (np.ndarray): 1D array of grating spatial frequencies in x.
        ay_list (np.ndarray): 1D array of grating spatial frequencies in y.
    """
    Npup = len(cx_list)
    cx0 = cx_list[idx_central]
    cy0 = cy_list[idx_central]

    phase_total = np.zeros(X.shape, dtype=float)
    mask_total = np.zeros(X.shape, dtype=bool)
    ax_list = np.zeros(Npup, dtype=float)
    ay_list = np.zeros(Npup, dtype=float)

    for i in range(Npup):
        cx = cx_list[i]
        cy = cy_list[i]

        rix = cx - cx0
        riy = cy - cy0
        rr = np.sqrt(rix**2 + riy**2)
        alpha_i = np.arctan2(riy, rix)

        ax = (nx + s * rr * np.cos(alpha_i)) / px
        ay = (ny + s * rr * np.sin(alpha_i)) / py
        ax_list[i] = ax
        ay_list[i] = ay

        phi_grating = 2.0 * np.pi * (ax * X + ay * Y)
        mask_i = (X - cx)**2 + (Y - cy)**2 <= R**2

        if l == 0:
            phi_i = phi_grating
        else:
            theta_local = np.arctan2(Y - cy, X - cx)
            phi_i = l * theta_local + phi_grating

        phase_total[mask_i] = phi_i[mask_i]
        mask_total = mask_total | mask_i

    return phase_total, mask_total, ax_list, ay_list
