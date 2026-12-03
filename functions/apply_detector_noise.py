import numpy as np

def apply_detector_noise(I_raw, Phi, t_exp, eta, sigma_read, N_FWC):
    I_norm = I_raw / np.sum(I_raw)
    N_total = Phi * t_exp
    n_bar = eta * N_total * I_norm

    n_peak = np.max(n_bar)
    pct = 100.0 * n_peak / N_FWC
    # print(f"  peak esperado: {n_peak:.1f} e- ({pct:.1f}% del full-well de {N_FWC} e-) -- ", end="")
    # if n_peak < 3.0 * sigma_read:
    #     print("MUY DEBIL: sube Phi o t_exp")
    # elif n_peak > 0.9 * N_FWC:
    #     print("cerca de saturar: baja Phi o t_exp si no lo buscabas")
    # else:
    #     print("rango razonable")

    n_shot = n_bar + np.sqrt(n_bar) * np.random.randn(*n_bar.shape)
    n_shot = np.maximum(n_shot, 0.0)

    n_read = sigma_read * np.random.randn(*I_raw.shape)
    n_raw = n_shot + n_read

    n_meas = np.minimum(n_raw, N_FWC)
    return n_meas
