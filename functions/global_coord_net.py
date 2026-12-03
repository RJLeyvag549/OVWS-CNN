"""
functions/global_coord_net.py

Arquitectura GlobalCoordNet: Red Convolucional con Canales de Coordenadas
para la Detección Global y Asignación Directa de los 19 Vórtices en el sensor OVWS (l=1).

Alternativa Neuronal directa al Algoritmo Húngaro y Pre-Tracking Morfológico.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AddCoords(nn.Module):
    """
    Agrega dos canales normalizados en [-1, 1] que representan las coordenadas cartesianas (X, Y).
    Rompe la invarianza traslacional estricta de las CNN y permite aprender
    la ubicación topológica absoluta de las 19 subaperturas del sensor.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, _, height, width = x.size()

        # Coordenada horizontal X en [-1, 1]
        xx = torch.linspace(-1.0, 1.0, width, device=x.device)
        xx = xx.view(1, 1, 1, width).repeat(batch_size, 1, height, 1)

        # Coordenada vertical Y en [-1, 1]
        yy = torch.linspace(-1.0, 1.0, height, device=x.device)
        yy = yy.view(1, 1, height, 1).repeat(batch_size, 1, 1, width)

        # Concatenar: (B, 1, H, W) -> (B, 3, H, W)
        return torch.cat([x, xx, yy], dim=1)


class GlobalCoordNet(nn.Module):
    """
    Entrada: Imagen global del plano de Fourier (B, 1, H, W) reescalada a (in_resolution, in_resolution).
    Salida: Tensor (B, 19, 2) con los desplazamientos residuales (dy, dx) en píxeles.
    """
    def __init__(self, in_resolution=256, num_subapertures=19):
        super().__init__()
        self.in_resolution = in_resolution
        self.num_subapertures = num_subapertures

        self.add_coords = AddCoords()

        # Entrada con CoordConv: 3 canales (Intensidad, CoordX, CoordY)
        self.conv0 = nn.Conv2d(3, 32, kernel_size=5, stride=1, padding=2)
        self.bn0   = nn.BatchNorm2d(32)

        # Extractor de características jerárquico
        self.features = nn.Sequential(
            # Nivel 1: 32 -> 64 (256x256 -> 128x128)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),

            # Nivel 2: 64 -> 128 (128x128 -> 64x64)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),

            # Nivel 3: 128 -> 192 (64x64 -> 32x32)
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),

            # Nivel 4: 192 -> 256 (32x32 -> 16x16)
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),

            # Nivel 5: 256 -> 256 con Adaptive Pooling a 4x4
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        flat_features = 256 * 4 * 4  # 4096

        # Cabeza de regresión para las 19 posiciones
        self.regressor = nn.Sequential(
            nn.Linear(flat_features, 512),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(128, num_subapertures * 2)  # 38 salidas continuas
        )

    def forward(self, x):
        # Asegurar resolución esperada (256x256)
        if x.shape[-2:] != (self.in_resolution, self.in_resolution):
            x = F.interpolate(x, size=(self.in_resolution, self.in_resolution), mode='bilinear', align_corners=False)

        x = self.add_coords(x)
        x = F.leaky_relu(self.bn0(self.conv0(x)), 0.1)
        feat = self.features(x)
        feat_flat = torch.flatten(feat, 1)
        out = self.regressor(feat_flat)
        return out.view(-1, self.num_subapertures, 2)


def predict_dynamic_centers_nn(model, If, ref_centroids, device='cuda', crop_box=None):
    """
    Inferencia de centros dinámicos usando GlobalCoordNet.
    
    Parámetros:
        model: GlobalCoordNet cargada en eval()
        If: Imagen global de Fourier (Ny_pad, Nx_pad)
        ref_centroids: Centros nominales de referencia (19, 2)
        device: 'cuda' o 'cpu'
        crop_box: (min_y, max_y, min_x, max_x) opcional para acotar a la región activa
    """
    model.eval()
    
    # Si se entrega crop_box, recortar para enfocar la red en la zona activa de las subaperturas
    if crop_box is not None:
        min_y, max_y, min_x, max_x = crop_box
        I_in = If[min_y:max_y, min_x:max_x].copy()
    else:
        I_in = If.copy()
        
    p_max = np.max(I_in)
    if p_max > 0:
        I_in = I_in / p_max

    tensor_in = torch.from_numpy(I_in).float().unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_delta = model(tensor_in).cpu().numpy()[0]  # (19, 2)

    # Las predicciones son los desplazamientos delta respecto a ref_centroids
    dynamic_centers = ref_centroids + pred_delta
    return dynamic_centers
