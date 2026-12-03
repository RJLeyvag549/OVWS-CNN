import numpy as np
import torch

def locate_spotnet_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, patch_size, model, device, override_centers=None):
    """
    Localiza los centroides de cada subapertura usando la red neuronal SpotNet sobre parches locales.
    
    Parámetros:
        If (np.ndarray): Imagen de intensidad del sensor en el plano focal.
        ax_list (list/np.ndarray): Coordenadas de frecuencia espacial x de las microlentes.
        ay_list (list/np.ndarray): Coordenadas de frecuencia espacial y de las microlentes.
        Nx_pad (int): Tamaño de padding en x.
        Ny_pad (int): Tamaño de padding en y.
        patch_size (int): Dimensión del parche de corte (ej. 64 o 128).
        model (torch.nn.Module): Modelo de red neuronal SpotNet cargado y en modo eval().
        device (torch.device/str): Dispositivo de ejecución ('cuda' o 'cpu').
        override_centers (np.ndarray | None): Si se provee, array (Npup, 2) [row (y), col (x)]
            con coordenadas dinámicas del pre-tracking (pretrack_vortex_hungarian).
            Cuando no es None, se usan estas coordenadas en vez de las calculadas con ax/ay.
        
    Retorna:
        centroids_global (np.ndarray): Npup x 2 array [row (y), col (x)] en coordenadas globales (0-based).
    """
    Npup = len(ax_list)
    half_patch = patch_size // 2
    patches = np.zeros((Npup, patch_size, patch_size), dtype=np.float32)
    origins = np.zeros((Npup, 2), dtype=np.float32)

    for i in range(Npup):
        if override_centers is not None:
            # Usar coordenadas dinámicas del pre-tracking
            cy_exp = int(np.round(override_centers[i, 0]))
            cx_exp = int(np.round(override_centers[i, 1]))
        else:
            cx_exp = int(np.round(ax_list[i] * Nx_pad) + Nx_pad // 2)
            cy_exp = int(np.round(ay_list[i] * Ny_pad) + Ny_pad // 2)

        r0 = cy_exp - half_patch
        r1 = cy_exp + half_patch
        c0 = cx_exp - half_patch
        c1 = cx_exp + half_patch

        patch = If[r0:r1, c0:c1]
        if patch.size == 0:   # parche fuera de los límites de imagen
            patches[i] = 0.0
            origins[i] = [r0, c0]
            continue
        p_max = np.max(patch)
        if p_max > 0:
            patch = patch / p_max

        patches[i] = patch.astype(np.float32)
        origins[i] = [r0, c0]

    # Inferencia en lote en GPU/CPU
    t_input = torch.from_numpy(patches).unsqueeze(1).to(device)
    with torch.no_grad():
        preds_local = model(t_input).cpu().numpy()  # [Npup, 2] -> [y_local, x_local]

    centroids_global = origins + preds_local
    return centroids_global
