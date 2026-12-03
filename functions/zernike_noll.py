import numpy as np

def noll_to_nm(j):
    """
    Convierte el índice Noll j (1-based) a los órdenes radial n y azimutal m.
    Fórmula analítica exacta de indexación de Noll (1976).
    """
    if j < 1:
        raise ValueError("El índice Noll j debe ser >= 1.")
    n = int(np.ceil((-1.0 + np.sqrt(1.0 + 8.0 * j)) / 2.0) - 1.0)
    return n


def zernike_noll_radial_orders(num_modes=10):
    """
    Retorna el arreglo de órdenes radiales n para los modos de Noll 1..num_modes.
    
    Ejemplo para 10 modos:
        array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3])
    """
    return np.array([noll_to_nm(j) for j in range(1, num_modes + 1)], dtype=np.float32)


def zernike_noll_basis(rho, theta):
    """
    Evaluate Zernike (Noll) modes 1-10 on a (rho, theta) grid.

    Returns:
        Z (np.ndarray): (*rho.shape, 10) array of modes 1..10 (0-indexed 0..9).
    """
    sz = rho.shape
    Z = np.zeros((*sz, 10), dtype=float)

    Z[..., 0] = np.ones(sz)
    Z[..., 1] = rho * np.sin(theta)
    Z[..., 2] = rho * np.cos(theta)
    Z[..., 3] = (rho**2) * np.sin(2.0 * theta)
    Z[..., 4] = 2.0 * (rho**2) - 1.0
    Z[..., 5] = (rho**2) * np.cos(2.0 * theta)
    Z[..., 6] = (rho**3) * np.sin(3.0 * theta)
    Z[..., 7] = (3.0 * (rho**3) - 2.0 * rho) * np.sin(theta)
    Z[..., 8] = (3.0 * (rho**3) - 2.0 * rho) * np.cos(theta)
    Z[..., 9] = (rho**3) * np.cos(3.0 * theta)

    return Z

def zernike_noll_single_mode(rho, theta, mode_noll):
    """
    Evaluate a single Zernike (Noll) mode 1-10 (1-based index).
    """
    if mode_noll == 1:
        return np.ones(rho.shape, dtype=float)
    elif mode_noll == 2:
        return rho * np.sin(theta)
    elif mode_noll == 3:
        return rho * np.cos(theta)
    elif mode_noll == 4:
        return (rho**2) * np.sin(2.0 * theta)
    elif mode_noll == 5:
        return 2.0 * (rho**2) - 1.0
    elif mode_noll == 6:
        return (rho**2) * np.cos(2.0 * theta)
    elif mode_noll == 7:
        return (rho**3) * np.sin(3.0 * theta)
    elif mode_noll == 8:
        return (3.0 * (rho**3) - 2.0 * rho) * np.sin(theta)
    elif mode_noll == 9:
        return (3.0 * (rho**3) - 2.0 * rho) * np.cos(theta)
    elif mode_noll == 10:
        return (rho**3) * np.cos(3.0 * theta)
    else:
        raise ValueError(f"mode_noll must be an integer between 1 and 10 (got {mode_noll}).")

def zernike_noll_derivatives(Xp, Yp, Rnorm):
    """
    Modal reconstruction matrix for Zernike (Noll) 1-10.

    Returns:
        A (np.ndarray): (2*Npup x 10) matrix.
    """
    N = len(Xp)
    num_modes = 10
    A = np.zeros((2 * N, num_modes), dtype=float)

    for i in range(N):
        x = Xp[i]
        y = Yp[i]
        r = np.sqrt(x**2 + y**2)
        if r == 0:
            r = 1e-12

        drhodx = (x / r) / Rnorm
        drhody = (y / r) / Rnorm
        dthetadx = -y / (r**2)
        dthetady = x / (r**2)

        rh = r / Rnorm
        th = np.arctan2(y, x)

        dZdrho = np.zeros(num_modes, dtype=float)
        dZdtheta = np.zeros(num_modes, dtype=float)

        # mode 1 (index 0): 0
        dZdrho[1] = np.sin(th);               dZdtheta[1] = rh * np.cos(th)
        dZdrho[2] = np.cos(th);               dZdtheta[2] = -rh * np.sin(th)
        dZdrho[3] = 2.0 * rh * np.sin(2*th);  dZdtheta[3] = 2.0 * (rh**2) * np.cos(2*th)
        dZdrho[4] = 4.0 * rh;                 dZdtheta[4] = 0.0
        dZdrho[5] = 2.0 * rh * np.cos(2*th);  dZdtheta[5] = -2.0 * (rh**2) * np.sin(2*th)
        dZdrho[6] = 3.0 * (rh**2) * np.sin(3*th);    dZdtheta[6] = 3.0 * (rh**3) * np.cos(3*th)
        dZdrho[7] = (9.0 * (rh**2) - 2.0) * np.sin(th); dZdtheta[7] = (3.0 * (rh**3) - 2.0 * rh) * np.cos(th)
        dZdrho[8] = (9.0 * (rh**2) - 2.0) * np.cos(th); dZdtheta[8] = -(3.0 * (rh**3) - 2.0 * rh) * np.sin(th)
        dZdrho[9] = 3.0 * (rh**2) * np.cos(3*th);    dZdtheta[9] = -3.0 * (rh**3) * np.sin(3*th)

        dZdx = dZdrho * drhodx + dZdtheta * dthetadx
        dZdy = dZdrho * drhody + dZdtheta * dthetady

        A[i, :] = dZdx
        A[i + N, :] = dZdy

    return A


def zernike_noll_derivatives_cartesian(Xp, Yp, Rnorm):
    """
    Modal reconstruction matrix for Zernike (Noll) 1-10 using exact Cartesian derivatives.
    Eliminates polar coordinate singularity at the origin (r = 0, central subaperture).

    Returns:
        A (np.ndarray): (2*Npup x 10) matrix where:
            A[:Npup, :] is dZ/dx
            A[Npup:, :] is dZ/dy
    """
    N = len(Xp)
    num_modes = 10
    A = np.zeros((2 * N, num_modes), dtype=float)

    R = float(Rnorm)
    R2 = R**2
    R3 = R**3

    for i in range(N):
        x = float(Xp[i])
        y = float(Yp[i])
        x2 = x**2
        y2 = y**2

        # --- dZ/dx (Filas 0..N-1) ---
        dZdx = np.zeros(num_modes, dtype=float)
        dZdx[0] = 0.0                                          # Z1: Piston
        dZdx[1] = 0.0                                          # Z2: Tilt Y (y/R)
        dZdx[2] = 1.0 / R                                      # Z3: Tip X (x/R)
        dZdx[3] = 2.0 * y / R2                                 # Z4: Astig. Obl. (2xy/R^2)
        dZdx[4] = 4.0 * x / R2                                 # Z5: Defocus (2(x^2+y^2)/R^2 - 1)
        dZdx[5] = 2.0 * x / R2                                 # Z6: Astig. Vert. ((x^2-y^2)/R^2)
        dZdx[6] = (6.0 * x * y) / R3                           # Z7: Trefoil Y ((3x^2y - y^3)/R^3)
        dZdx[7] = (6.0 * x * y) / R3                           # Z8: Coma Y ((3r^2-2)y/R^3)
        dZdx[8] = (9.0 * x2 + 3.0 * y2 - 2.0 * R2) / R3        # Z9: Coma X ((3r^2-2)x/R^3)
        dZdx[9] = (3.0 * x2 - 3.0 * y2) / R3                   # Z10: Trefoil X ((x^3 - 3xy^2)/R^3)

        # --- dZ/dy (Filas N..2N-1) ---
        dZdy = np.zeros(num_modes, dtype=float)
        dZdy[0] = 0.0                                          # Z1: Piston
        dZdy[1] = 1.0 / R                                      # Z2: Tilt Y (y/R)
        dZdy[2] = 0.0                                          # Z3: Tip X (x/R)
        dZdy[3] = 2.0 * x / R2                                 # Z4: Astig. Obl. (2xy/R^2)
        dZdy[4] = 4.0 * y / R2                                 # Z5: Defocus (2(x^2+y^2)/R^2 - 1)
        dZdy[5] = -2.0 * y / R2                                # Z6: Astig. Vert. ((x^2-y^2)/R^2)
        dZdy[6] = (3.0 * x2 - 3.0 * y2) / R3                   # Z7: Trefoil Y ((3x^2y - y^3)/R^3)
        dZdy[7] = (3.0 * x2 + 9.0 * y2 - 2.0 * R2) / R3        # Z8: Coma Y ((3r^2-2)y/R^3)
        dZdy[8] = (6.0 * x * y) / R3                           # Z9: Coma X ((3r^2-2)x/R^3)
        dZdy[9] = (-6.0 * x * y) / R3                          # Z10: Trefoil X ((x^3 - 3xy^2)/R^3)

        A[i, :] = dZdx
        A[i + N, :] = dZdy

    return A


