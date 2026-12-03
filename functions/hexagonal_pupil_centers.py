import numpy as np
# Nsq es el tamano del cuadrado de trabajo en pixeles
def hexagonal_pupil_centers(Nsq):
    """
    Subaperture centers for a 19-lenslet hexagonal S-H array.

    Parameters:
        Nsq (int): side length [px] of the SQUARE working canvas.

    Returns:
        cx_list (np.ndarray): 1D array of x coordinates of centers.
        cy_list (np.ndarray): 1D array of y coordinates of centers.
        idx_central (int): 0-based index of the central subaperture.
        R (int): subaperture radius [px].
        total_w (float): bounding box width [px].
        total_h (float): bounding box height [px].
    """
    Rmax_h = Nsq / 10.0
    Rmax_v = Nsq / (2.0 + 4.0 * np.sqrt(3.0))
    R = int(np.floor(min(Rmax_h, Rmax_v)))

    total_w = 10.0 * R
    total_h = (2.0 + 4.0 * np.sqrt(3.0)) * R

    x_shift = -total_w / 2.0
    y_shift = -total_h / 2.0

    dy = R * np.sqrt(3.0)
    y_centers = y_shift + R + np.arange(5) * dy

    x_row5 = x_shift + R + np.arange(5) * 2 * R   # row 3 (middle): 5 subapertures
    x_row4 = x_shift + 2 * R + np.arange(4) * 2 * R  # rows 2 & 4: 4 subapertures
    x_row3 = x_shift + 3 * R + np.arange(3) * 2 * R  # rows 1 & 5: 3 subapertures

    row_pattern = [x_row3, x_row4, x_row5, x_row4, x_row3]

    cx_list = []
    cy_list = []
    for r in range(5):
        xs = row_pattern[r]
        for x_val in xs:
            cx_list.append(x_val)
            cy_list.append(y_centers[r])

    cx_list = np.array(cx_list, dtype=float)
    cy_list = np.array(cy_list, dtype=float)

    # Central subaperture (0-indexed: index 9 corresponds to MATLAB 10)
    idx_central = 9

    return cx_list, cy_list, idx_central, R, total_w, total_h
