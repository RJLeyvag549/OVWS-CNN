"""
inferencia/train_spotnet_v15.py

Entrenamiento de SpotNet-v15 con mezcla equilibrada de datasets:
- Limpio: dataset_patches_128_20k_train.npy  (generado por npz_to_npy.py)
- Ruidoso: dataset_patches_128_20k_noisy_train.npy

Estrategia SSD + mmap:
  Los archivos .npy sin comprimir viven en el SSD.
  numpy los mapea en memoria virtual (mmap_mode='r'): el SO carga solo
  las paginas que el DataLoader necesita en cada batch. Nunca se asigna
  el array completo en RAM; el SO expulsa las paginas frias automaticamente.
  Esto permite entrenar con los 20 000 muestras completas (304 000 parches)
  con cualquier cantidad de RAM disponible.
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from model_spotnet import SpotNet
from model_spotnet_5C import SpotNet5C


# ---------------------------------------------------------------------------
# Dataset que lee desde un .npy mmapeado (acceso O(1) por indice, sin RAM)
# ---------------------------------------------------------------------------

class MmapPatchDataset(Dataset):
    """Lee parches y targets desde archivos .npy mapeados en memoria.
    El SO gestiona que paginas estan en RAM: sin overflow, sin copia extra."""

    def __init__(self, patches_npy: str, targets_npy: str, max_samples: int = None):
        if not os.path.exists(patches_npy):
            print(f"Error: '{patches_npy}' no encontrado.")
            print("  Ejecuta primero: python inferencia/npz_to_npy.py")
            sys.exit(1)

        self.patches = np.load(patches_npy, mmap_mode='r')  # (N, H, W)
        self.targets = np.load(targets_npy, mmap_mode='r')  # (N, 2)

        if max_samples is not None:
            self.patches = self.patches[:max_samples]
            self.targets = self.targets[:max_samples]

        self.n = len(self.patches)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # .copy() materializa solo este parche (~64 KB) en RAM
        patch = torch.from_numpy(self.patches[idx].copy()).float().unsqueeze(0)
        target = torch.from_numpy(self.targets[idx].copy()).float()
        return patch, target


# ---------------------------------------------------------------------------
# Funcion de entrenamiento
# ---------------------------------------------------------------------------

def train_spotnet_mixed(
    clean_train_npy='dataset_patches_128_20k_train.npy',
    clean_val_npy='dataset_patches_128_20k_val.npy',
    clean_train_tgt='dataset_patches_128_20k_train_tgt.npy',
    clean_val_tgt='dataset_patches_128_20k_val_tgt.npy',
    noisy_train_npy='dataset_patches_128_20k_noisy_train.npy',
    noisy_val_npy='dataset_patches_128_20k_noisy_val.npy',
    noisy_train_tgt='dataset_patches_128_20k_noisy_train_tgt.npy',
    noisy_val_tgt='dataset_patches_128_20k_noisy_val_tgt.npy',
    epochs=30,
    batch_size=128,
    lr=1e-4,
    model_save_name='spotnet_model_v17.pth',
    beta=1.0,
    warmup_epochs=5,
    max_samples=None,
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*75}")
    print(f"   ENTRENAMIENTO SPOTNET-v15 (DATASET MIXTO: LIMPIO + RUIDO DETECTOR)")
    print(f"{'='*75}")
    print(f"Dispositivo activo: {device}")
    if device.type == 'cuda':
        print(f"GPU Detectada:      {torch.cuda.get_device_name(0)}")

    inf_dir = os.path.dirname(__file__)

    def p(name):
        return os.path.join(inf_dir, name)

    print(f"\n[SSD + mmap] Mapeando archivos .npy desde disco:")
    train_clean_ds = MmapPatchDataset(p(clean_train_npy), p(clean_train_tgt), max_samples)
    val_clean_ds   = MmapPatchDataset(p(clean_val_npy),   p(clean_val_tgt))
    train_noisy_ds = MmapPatchDataset(p(noisy_train_npy), p(noisy_train_tgt), max_samples)
    val_noisy_ds   = MmapPatchDataset(p(noisy_val_npy),   p(noisy_val_tgt))

    patch_size = train_clean_ds.patches.shape[1]

    train_ds = ConcatDataset([train_clean_ds, train_noisy_ds])
    val_ds   = ConcatDataset([val_clean_ds,   val_noisy_ds])

    # num_workers=0: sin procesos hijos (evita page-file overflow en Windows)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=(device.type == 'cuda'))
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))

    n_tr_half = len(train_ds) // 2
    n_va_half = len(val_ds) // 2
    print(f"\nDistribucion del entrenamiento mixto (mmap sobre SSD):")
    print(f"  Parches Entrenamiento: {len(train_ds):,} ({n_tr_half:,} limpios + {n_tr_half:,} ruidosos)")
    print(f"  Parches Validacion:    {len(val_ds):,} ({n_va_half:,} limpios + {n_va_half:,} ruidosos)")
    print(f"  Parche tamano:         {patch_size}x{patch_size}")
    print(f"  Configuracion:         LR={lr}, Warmup={warmup_epochs} eps, Batch={batch_size}, Beta={beta}")
    print(f"{'='*75}\n")

    # Inicializar modelo
    if patch_size == 128:
        print("Arquitectura: SpotNet-5C (5 Capas Convolucionales para parches de 128x128)")
        model = SpotNet5C(patch_size=patch_size).to(device)
    else:
        print("Arquitectura: SpotNet estandar (4 Capas Convolucionales)")
        model = SpotNet(patch_size=patch_size).to(device)

    criterion = nn.SmoothL1Loss(beta=beta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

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
    model_save_path = os.path.join(inf_dir, model_save_name)

    start_time = time.time()
    print(f"Iniciando entrenamiento por {epochs} epocas...\n")

    for epoch in range(1, epochs + 1):
        # Entrenamiento
        model.train()
        train_loss = 0.0
        n_train_batches = 0
        for images, targets in train_loader:
            images  = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss / max(n_train_batches, 1)

        # Validacion
        model.eval()
        val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images  = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                val_loss += criterion(model(images), targets).item()
                n_val_batches += 1

        avg_val_loss = val_loss / max(n_val_batches, 1)
        curr_lr = optimizer.param_groups[0]['lr']

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_save_path)
            mark = "(*) MEJOR"
        else:
            mark = ""

        print(f"Epoca [{epoch:02d}/{epochs:02d}] | LR: {curr_lr:.2e} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} {mark}")

    elapsed_min = (time.time() - start_time) / 60.0
    print(f"\n{'='*75}")
    print(f"Entrenamiento completado en {elapsed_min:.2f} minutos!")
    print(f"Mejor Val Loss: {best_val_loss:.6f}")
    print(f"Modelo guardado en: '{model_save_path}'")
    print(f"{'='*75}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Entrenar SpotNet-v15 con mezcla equilibrada Limpio + Ruido (mmap SSD)")
    parser.add_argument('--clean_train_npy',  type=str, default='dataset_patches_128_20k_train.npy')
    parser.add_argument('--clean_val_npy',    type=str, default='dataset_patches_128_20k_val.npy')
    parser.add_argument('--clean_train_tgt',  type=str, default='dataset_patches_128_20k_train_tgt.npy')
    parser.add_argument('--clean_val_tgt',    type=str, default='dataset_patches_128_20k_val_tgt.npy')
    parser.add_argument('--noisy_train_npy',  type=str, default='dataset_patches_128_20k_noisy_train.npy')
    parser.add_argument('--noisy_val_npy',    type=str, default='dataset_patches_128_20k_noisy_val.npy')
    parser.add_argument('--noisy_train_tgt',  type=str, default='dataset_patches_128_20k_noisy_train_tgt.npy')
    parser.add_argument('--noisy_val_tgt',    type=str, default='dataset_patches_128_20k_noisy_val_tgt.npy')
    parser.add_argument('--model_save_name',  type=str, default='spotnet_model_v17.pth')
    parser.add_argument('--epochs',           type=int, default=30)
    parser.add_argument('--batch_size',       type=int, default=128)
    parser.add_argument('--lr',               type=float, default=1e-4)
    parser.add_argument('--warmup_epochs',    type=int, default=5)
    parser.add_argument('--beta',             type=float, default=1.0)
    parser.add_argument('--max_samples',      type=int, default=None,
                        help="Limitar N muestras por dataset (None = todos)")
    args = parser.parse_args()

    train_spotnet_mixed(
        clean_train_npy=args.clean_train_npy,
        clean_val_npy=args.clean_val_npy,
        clean_train_tgt=args.clean_train_tgt,
        clean_val_tgt=args.clean_val_tgt,
        noisy_train_npy=args.noisy_train_npy,
        noisy_val_npy=args.noisy_val_npy,
        noisy_train_tgt=args.noisy_train_tgt,
        noisy_val_tgt=args.noisy_val_tgt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        model_save_name=args.model_save_name,
        beta=args.beta,
        warmup_epochs=args.warmup_epochs,
        max_samples=args.max_samples,
    )
