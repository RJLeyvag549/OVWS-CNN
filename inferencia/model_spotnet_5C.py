"""
inferencia/model_spotnet_5C.py

Definicion de la Red Neuronal Personalizada SpotNet de 5 Capas (SpotNet-5C) para 128x128 px.
Diseñada especificamente para parches de 128x128 px con resolucion nativa 1:1,
incorporando canales de coordenadas espaciales continuas (CoordConv), 5 bloques convolucionales
con activacion LeakyReLU (slope=0.1), Batch Normalization y AdaptiveAvgPool2d((4, 4))
para un campo receptivo global optimizado y regresion sub-pixel sin truncamiento.
"""

import torch
import torch.nn as nn

class AddCoords(nn.Module):
    """
    Modulo CoordConv (Liu et al., 2018).
    Concatena dos canales extra con cuadriculas de coordenadas cartesianas X e Y
    normalizadas en el rango [-1, 1] al tensor de entrada.
    """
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

class SpotNet5C(nn.Module):
    """
    SpotNet-5C (5 Convoluciones para 128x128 px):
    Entrada: Tensor de parche (Batch, 1, 128, 128)
    Salida: Tensor de centroide (Batch, 2) -> [y_local, x_local] en pixeles continuos.
    """
    def __init__(self, in_channels=1, patch_size=128):
        super(SpotNet5C, self).__init__()

        self.coord_adder = AddCoords()

        # Bloque Convolucional 1: 128x128 -> 64x64
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Bloque Convolucional 2: 64x64 -> 32x32
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Bloque Convolucional 3: 32x32 -> 16x16
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Bloque Convolucional 4: 16x16 -> 8x8
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Bloque Convolucional 5: 8x8 -> 4x4 (Campo Receptivo Global)
        self.conv5 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        # Cabeza de Regresion Densa (2048 -> 128 -> 2)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.coord_adder(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        coords = self.regressor(x)
        return coords

if __name__ == '__main__':
    dummy_input = torch.randn(8, 1, 128, 128)
    model = SpotNet5C(patch_size=128)
    output = model(dummy_input)
    print(f"Test SpotNet-5C exitoso:")
    print(f"  Forma de entrada: {dummy_input.shape}")
    print(f"  Forma de salida:  {output.shape}")
