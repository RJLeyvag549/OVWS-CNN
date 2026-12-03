"""
inferencia/train_spotnet_v19.py

Script de entrenamiento para SpotNet v19.
Características Técnicas y Optimización de Velocidad + Memoria:
1. Máxima Velocidad (RAM Nativa):
   - Carga directa del dataset en memoria para máxima tasa de transferencia a GPU.
   - Liberación explícita de variables temporales y recolección de basura por época (gc.collect).
   - pin_memory=False y num_workers=0 para evitar la fragmentación de memoria de Windows.
2. Arquitectura: SpotNet5C (5 bloques convolucionales + CoordConv + BatchNorm + LeakyReLU + AdaptiveAvgPool2d((4, 4))).
   Idéntica a la arquitectura ganadora de SpotNet v15 para parches de 128x128.
3. Scheduler con Warmup Progresivo:
   5 épocas de Warmup lineal seguidas de Cosine Annealing decay hasta 1e-6.
4. Función de Pérdida: Smooth L1 Loss (beta=1.0) con AdamW (weight_decay=1e-4).
5. Métricas de Precisión: Registra en cada época el RMSE subpíxel en píxeles tanto en Train como en Val.

Uso:
    python inferencia/train_spotnet_v19.py --dataset inferencia/dataset_patches_128_v19.npz --epochs 35 --lr 5e-4 --batch_size 128
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import sys
import gc
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from inferencia.model_spotnet_5C import SpotNet5C


import zipfile
import struct

def load_mmap_from_npz(npz_path, key):
    """Crea un memmap directo al array binario sin comprimir dentro del .npz sin cargar en RAM."""
    zf = zipfile.ZipFile(npz_path)
    info = zf.getinfo(key + '.npy')
    with open(npz_path, 'rb') as f:
        # Leer longitudes reales de filename y extra field del Local File Header del ZIP
        f.seek(info.header_offset + 26)
        fn_len, ext_len = struct.unpack('<HH', f.read(4))
        data_start = info.header_offset + 30 + fn_len + ext_len
        f.seek(data_start)
        header = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, version=header)
        offset = f.tell()
    return np.memmap(npz_path, dtype=dtype, mode='r', offset=offset, shape=shape)


class MmapPatchDataset(Dataset):
    """Dataset de alto rendimiento que lee parches desde SSD bajo demanda vía mmap (RAM usada: < 50 MB)."""
    def __init__(self, patches_mmap, targets_mmap):
        self.patches = patches_mmap
        self.targets = targets_mmap
        self.n = len(self.patches)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        patch = torch.from_numpy(self.patches[idx].copy()).float().unsqueeze(0)
        target = torch.from_numpy(self.targets[idx].copy()).float()
        return patch, target


def train_spotnet_v19(
    dataset_path='inferencia/dataset_patches_128_v19.npz',
    output_model='inferencia/spotnet_model_v19.pth',
    resume_model=None,
    epochs=35,
    batch_size=128,
    lr=5e-4,
    warmup_epochs=5,
    weight_decay=1e-4,
    beta=1.0
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*75}")
    print(f"   ENTRENAMIENTO SPOTNET V19 ({device.type.upper()})")
    print(f"{'='*75}")
    if device.type == 'cuda':
        print(f"  GPU Detectada:    {torch.cuda.get_device_name(0)}")
        print(f"  VRAM Total:       {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print(f"  Dataset:          {dataset_path}")
    print(f"  Modelo destino:   {output_model}")
    print(f"  Modo:             {'FINE-TUNING sobre ' + resume_model if resume_model else 'ENTRENAMIENTO DESDE CERO (Opción B)'}")
    print(f"  Arquitectura:     SpotNet5C (5 bloques convolucionales + CoordConv)")
    print(f"  Modo Memoria:     RAM Directa Ultra-Rápida con Limpieza Automática")
    print(f"  Épocas totales:   {epochs} (con {warmup_epochs} épocas de Warmup)")
    print(f"  Batch size:       {batch_size}")
    print(f"  Learning Rate:    {lr:.2e}")
    print(f"  Smooth L1 Beta:   {beta}")
    print(f"{'='*75}\n")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"No se encontró el dataset en '{dataset_path}'")

    print("Mapeando dataset .npz en SSD vía mmap (Cero RAM requerida)...")
    t0 = time.time()
    train_x = load_mmap_from_npz(dataset_path, 'train_patches')
    train_y = load_mmap_from_npz(dataset_path, 'train_targets')
    val_x   = load_mmap_from_npz(dataset_path, 'val_patches')
    val_y   = load_mmap_from_npz(dataset_path, 'val_targets')

    print(f"  Mapeado en {time.time()-t0:.2f} s:")
    print(f"  Train: {len(train_x):,} parches | Targets std: {np.std(train_y):.2f} px")
    print(f"  Val:   {len(val_x):,} parches")

    train_ds = MmapPatchDataset(train_x, train_y)
    val_ds   = MmapPatchDataset(val_x, val_y)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False
    )

    # 1. Instanciar SpotNet5C idéntica a v15
    model = SpotNet5C(in_channels=1, patch_size=128).to(device)

    # 2. Cargar pesos si es fine-tuning
    if resume_model:
        if not os.path.exists(resume_model):
            raise FileNotFoundError(f"No se encontró el modelo: {resume_model}")
        print(f"-> Cargando pesos de '{resume_model}'...")
        state_dict = torch.load(resume_model, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        print("   Pesos cargados exitosamente.")

    # 3. Criterio y Optimizador
    criterion = nn.SmoothL1Loss(beta=beta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 4. Scheduler con Warmup Progresivo (La clave del éxito de v15)
    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_loss = float('inf')
    start_time = time.time()
    print(f"\nIniciando entrenamiento por {epochs} épocas...\n")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_se = 0.0
        n_train_samples = 0

        for x_b, y_b in train_loader:
            x_b = x_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)

            optimizer.zero_grad()
            pred = model(x_b)
            loss = criterion(pred, y_b)
            loss.backward()
            optimizer.step()

            bs = x_b.size(0)
            train_loss += loss.item() * bs
            train_se += torch.sum((pred - y_b) ** 2).item()
            n_train_samples += bs

        scheduler.step()
        avg_train_loss = train_loss / n_train_samples
        train_rmse = np.sqrt(train_se / (n_train_samples * 2))

        # Validación
        model.eval()
        val_loss = 0.0
        val_se = 0.0
        n_val_samples = 0

        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v = x_v.to(device, non_blocking=True)
                y_v = y_v.to(device, non_blocking=True)

                pred_v = model(x_v)
                loss_v = criterion(pred_v, y_v)

                bs = x_v.size(0)
                val_loss += loss_v.item() * bs
                val_se += torch.sum((pred_v - y_v) ** 2).item()
                n_val_samples += bs

        avg_val_loss = val_loss / n_val_samples
        val_rmse = np.sqrt(val_se / (n_val_samples * 2))
        curr_lr = optimizer.param_groups[0]['lr']

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), output_model)
            marker = " [* MEJOR GUARDADO]"
        else:
            marker = ""

        print(f"Época [{epoch:02d}/{epochs:02d}] | LR: {curr_lr:.2e} | "
              f"Train Loss: {avg_train_loss:.5f} (RMSE: {train_rmse:.3f} px) | "
              f"Val Loss: {avg_val_loss:.5f} (RMSE: {val_rmse:.3f} px){marker}")

        # Limpieza activa de fragmentación de memoria al final de cada época
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    elapsed_min = (time.time() - start_time) / 60.0
    print(f"\n{'='*75}")
    print(f"Entrenamiento completado en {elapsed_min:.2f} minutos.")
    print(f"Mejor Modelo guardado en: '{output_model}' (Val Loss: {best_val_loss:.6f})")
    print(f"{'='*75}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Entrenador de SpotNet v19")
    parser.add_argument('--dataset', type=str, default='inferencia/dataset_patches_128_v19.npz')
    parser.add_argument('--output', type=str, default='inferencia/spotnet_model_v19.pth')
    parser.add_argument('--resume', type=str, default=None, help="Ruta a modelo previo para Fine-Tuning")
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()

    train_spotnet_v19(
        dataset_path=args.dataset,
        output_model=args.output,
        resume_model=args.resume,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_epochs=args.warmup
    )
