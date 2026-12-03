"""
inferencia/model_patchnet.py

Arquitectura PatchNet (Resolución Optimizada 512x512):
Red Convolucional de 6 Etapas Convolucionales + Canales CoordConv
para la detección global y recentrado automático de los 19 parches en el sensor OVWS (l=1).

Diseño Físico:
- Entrada de 512x512 px sobre la ROI activa para preservar el pozo oscuro central (r ~4-5 px).
- 6 Convoluciones para garantizar un campo receptivo global capaz de resolver colisiones e invasiones.
- Salida de 38 valores continuos: [dy_1, dx_1, ..., dy_19, dx_19] para las 19 subaperturas.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AddCoords(nn.Module):
    """Modulo CoordConv: concatena cuadriculas cartesianas continuas X e Y en [-1, 1]."""
    def __init__(self):
        super(AddCoords, self).__init__()

    def forward(self, input_tensor):
        batch_size, _, height, width = input_tensor.shape

        y_coords = torch.linspace(-1.0, 1.0, steps=height, device=input_tensor.device)
        y_grid = y_coords.view(1, 1, height, 1).repeat(batch_size, 1, 1, width)

        x_coords = torch.linspace(-1.0, 1.0, steps=width, device=input_tensor.device)
        x_grid = x_coords.view(1, 1, 1, width).repeat(batch_size, 1, height, 1)

        out = torch.cat([input_tensor, x_grid, y_grid], dim=1)
        return out


class PatchNet(nn.Module):
    """
    PatchNet: 6 Convoluciones progresivas + CoordConv + Regresor MLP.
    Entrada: (Batch, 1, 512, 512)
    Salida:  (Batch, 19, 2) -> Desplazamientos [dy, dx] por subapertura.
    """
    def __init__(self, in_resolution=512, num_subapertures=19):
        super(PatchNet, self).__init__()
        self.in_resolution = in_resolution
        self.num_subapertures = num_subapertures

        self.coord_adder = AddCoords()

        # Capa Conv 1 (CoordConv): 3 canales (I, X, Y) -> 32 filtros (512 -> 256)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Capa Conv 2: 32 -> 64 filtros (256 -> 128)
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Capa Conv 3: 64 -> 128 filtros (128 -> 64)
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Capa Conv 4: 128 -> 192 filtros (64 -> 32)
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(192),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Capa Conv 5: 192 -> 256 filtros (32 -> 16)
        self.conv5 = nn.Sequential(
            nn.Conv2d(in_channels=192, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Capa Conv 6: 256 -> 256 filtros con Adaptive Pooling a (4, 4)
        self.conv6 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        # Cabeza de Regresion Densa (256 * 4 * 4 = 4096 -> 256 -> 38)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(256, num_subapertures * 2)  # 38 salidas
        )

    def forward(self, x):
        if x.shape[-2:] != (self.in_resolution, self.in_resolution):
            x = F.interpolate(x, size=(self.in_resolution, self.in_resolution), mode='bilinear', align_corners=False)

        x = self.coord_adder(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        out = self.regressor(x)
        return out.view(-1, self.num_subapertures, 2)


def predict_patchnet_centers(model, If, ref_centroids, device='cuda', crop_box=None):
    """Inferencia de centros dinámicos usando PatchNet sobre la zona activa con resize idéntico al dataset."""
    import scipy.ndimage as ndi
    model.eval()

    if crop_box is not None:
        min_y, max_y, min_x, max_x = crop_box
        I_roi = If[min_y:max_y, min_x:max_x].copy()
    else:
        I_roi = If.copy()

    # 1. Clampear valores negativos causados por el ruido del detector
    I_roi = np.maximum(I_roi, 0.0).astype(np.float32)

    # 2. Normalización previa al zoom
    max_v = float(np.max(I_roi))
    if max_v > 0:
        I_roi /= max_v

    # 3. Zoom exacto con scipy.ndimage (order=1, bilinear) idéntico a generate_dataset_patch.py
    in_res = model.in_resolution
    zoom_y = in_res / I_roi.shape[0]
    zoom_x = in_res / I_roi.shape[1]
    I_resized = ndi.zoom(I_roi, (zoom_y, zoom_x), order=1).astype(np.float32)

    # 4. Normalización final
    max_r = float(np.max(I_resized))
    if max_r > 0:
        I_resized /= max_r

    tensor_in = torch.from_numpy(I_resized).float().unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_delta = model(tensor_in).cpu().numpy()[0]

    dynamic_centers = ref_centroids + pred_delta
    return dynamic_centers
