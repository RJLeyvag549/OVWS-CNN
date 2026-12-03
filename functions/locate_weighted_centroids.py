import numpy as np

def locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, win, override_centers=None):
    """
    Intensity-weighted centroid spot localisation.

    Parámetros adicionales:
        override_centers (np.ndarray | None): Si se provee, array (Npup, 2) [row (y), col (x)]
            con coordenadas dinámicas del pre-tracking (pretrack_vortex_hungarian).
            Cuando no es None, se usan estas coordenadas en vez de las calculadas con ax/ay.

    Returns:
        centroids (np.ndarray): Npup x 2 array [row (y), col (x)] in 0-based pixel units.
    """
    Npup = len(ax_list)
    centroids = np.zeros((Npup, 2), dtype=float)

    for i in range(Npup):
        if override_centers is not None:
            # Usar coordenadas dinámicas del pre-tracking
            cy_exp = int(np.round(override_centers[i, 0]))
            cx_exp = int(np.round(override_centers[i, 1]))
        else:
            # Convert grating frequencies (ax, ay) to padded Fourier coordinates (0-based)
            cx_exp = int(np.round(ax_list[i] * Nx_pad) + Nx_pad // 2)
            cy_exp = int(np.round(ay_list[i] * Ny_pad) + Ny_pad // 2)

        x1 = max(0, cx_exp - win)
        x2 = min(Nx_pad - 1, cx_exp + win)
        y1 = max(0, cy_exp - win)
        y2 = min(Ny_pad - 1, cy_exp + win)

        patch = If[y1:y2+1, x1:x2+1]
        x_coords = np.arange(x1, x2 + 1)
        y_coords = np.arange(y1, y2 + 1)
        Xp, Yp = np.meshgrid(x_coords, y_coords)

        sumw = np.sum(patch)
        if sumw > 0:
            cx_cm = np.sum(patch * Xp) / sumw
            cy_cm = np.sum(patch * Yp) / sumw
        else:
            cx_cm = cx_exp
            cy_cm = cy_exp

        centroids[i, :] = [cy_cm, cx_cm]

    return centroids
