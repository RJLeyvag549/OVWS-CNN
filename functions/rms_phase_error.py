import numpy as np

def rms_phase_error(phi_intro, phi_rec, mask=None, remove_piston=False):
    if mask is None:
        mask = np.ones(phi_intro.shape, dtype=bool)

    # Asegurar dimensión 3D para manejar una sola imagen o un stack de N imágenes
    if phi_rec.ndim == 2:
        phi_rec_3d = phi_rec[:, :, np.newaxis]
    else:
        phi_rec_3d = phi_rec

    N = phi_rec_3d.shape[2]
    theta = np.full(phi_rec_3d.shape, np.nan, dtype=float)
    rms_k = np.zeros(N, dtype=float)

    for k in range(N):
        phi_k = phi_rec_3d[:, :, k]
        theta_k = phi_intro - phi_k

        valid = mask & ~np.isnan(theta_k)
        v = theta_k[valid]

        if remove_piston and len(v) > 0:
            v = v - np.mean(v)

        if len(v) > 0:
            rms_k[k] = np.sqrt(np.mean(v**2))
        else:
            rms_k[k] = np.nan

        tmp = np.full(theta_k.shape, np.nan, dtype=float)
        tmp[valid] = theta_k[valid]
        theta[:, :, k] = tmp

    rms_mean = float(np.nanmean(rms_k))
    
    if phi_rec.ndim == 2:
        theta = theta[:, :, 0]
        rms_k = rms_k[0]

    return rms_k, rms_mean, theta
