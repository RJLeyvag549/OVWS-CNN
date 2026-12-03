import numpy as np

def propagate_fourier_plane(Uin, pad_factor):
    """
    Simulate the Fourier-plane intensity of an SLM field.

    Returns:
        If (np.ndarray): Normalized Fourier-plane intensity (peak = 1).
        Nx_pad (int): Padded array width.
        Ny_pad (int): Padded array height.
    """
    Ny0, Nx0 = Uin.shape
    Ny_pad = int(pad_factor * Ny0)
    Nx_pad = int(pad_factor * Nx0)

    Uin_pad = np.zeros((Ny_pad, Nx_pad), dtype=np.complex64)
    Uin_pad[0:Ny0, 0:Nx0] = Uin.astype(np.complex64)

    Uf = np.fft.fftshift(np.fft.fft2(Uin_pad))
    If = (np.abs(Uf)**2).astype(np.float32)
    max_val = np.max(If)
    if max_val > 0:
        If = If / max_val

    return If, Nx_pad, Ny_pad
