"""
functions/pretrack_vortex_patchnet.py

Módulo de Pre-Tracking Dinámico usando la red neuronal PatchNet (OVWS, l=1).
Carga el modelo entrenado y predice simultáneamente los 19 centros dinámicos de los vórtices
a partir de la imagen global de Fourier.
"""

import os
import sys
import numpy as np
import torch

# Asegurar que la raíz del proyecto esté en sys.path para resolución de paquetes
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from inferencia.model_patchnet import PatchNet, predict_patchnet_centers

# Cache del modelo para no recargarlo de disco en cada frame si se usa en bucle
_CACHED_MODEL = None
_CACHED_CROP_BOX = None
_DEVICE = None


def load_patchnet_model(
    model_weights='inferencia/patchnet_model_v1.pth',
    device=None
):
    """Carga los pesos de PatchNet de manera autónoma sin depender de archivos de dataset."""
    global _CACHED_MODEL, _CACHED_CROP_BOX, _DEVICE

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _DEVICE = device

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Resolver ruta de pesos
    if not os.path.isabs(model_weights):
        model_weights = os.path.join(base_dir, model_weights)

    if not os.path.exists(model_weights):
        raise FileNotFoundError(f"No se encontró el modelo de PatchNet en: {model_weights}")

    model = PatchNet(in_resolution=512, num_subapertures=19).to(device)
    model.load_state_dict(torch.load(model_weights, map_location=device))
    model.eval()

    _CACHED_MODEL = model
    _CACHED_CROP_BOX = None
    return model, None


def pretrack_vortex_patchnet(If, ref_centroids, model=None, crop_box=None, device=None):
    """
    Infiere los centros dinámicos de los 19 vórtices usando PatchNet.

    Parámetros:
        If (np.ndarray): Imagen completa del plano de Fourier (4320x4320 o similar).
        ref_centroids (np.ndarray): Coordenadas de referencia (19, 2) [y, x].
        model (nn.Module, opcional): Modelo PatchNet cargado. Si es None, usa el modelo en caché o lo carga.
        crop_box (array-like, opcional): [min_y, max_y, min_x, max_x].
        device (str, opcional): 'cuda' o 'cpu'.

    Retorna:
        dynamic_centers (np.ndarray): (19, 2) [y, x] centros dinámicos predichos.
        pred_delta (np.ndarray): (19, 2) [dy, dx] desplazamientos respecto a referencia.
    """
    global _CACHED_MODEL, _CACHED_CROP_BOX, _DEVICE

    if model is None:
        if _CACHED_MODEL is None:
            load_patchnet_model(device=device)
        model = _CACHED_MODEL
        crop_box = _CACHED_CROP_BOX if crop_box is None else crop_box
        dev = _DEVICE
    else:
        dev = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')

    # Si aún no hay crop_box definido, estimarlo con el margen estándar de 220 px
    if crop_box is None:
        margin = 220
        min_y = max(0, int(np.min(ref_centroids[:, 0]) - margin))
        max_y = int(np.max(ref_centroids[:, 0]) + margin)
        min_x = max(0, int(np.min(ref_centroids[:, 1]) - margin))
        max_x = int(np.max(ref_centroids[:, 1]) + margin)
        crop_box = np.array([min_y, max_y, min_x, max_x])

    dynamic_centers = predict_patchnet_centers(
        model=model,
        If=If,
        ref_centroids=ref_centroids,
        device=dev,
        crop_box=crop_box
    )
    pred_delta = dynamic_centers - ref_centroids

    return dynamic_centers, pred_delta

