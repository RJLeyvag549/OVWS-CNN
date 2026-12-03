"""
inferencia/train_patchnet.py

Entrenamiento de PatchNet para la detección y recentrado automático de los 19 parches (OVWS, l=1).
Lee datasets empaquetados en formato .npz (con train/val/test pre-particionados).
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Importar arquitectura PatchNet
from model_patchnet import PatchNet


class PatchNetDataset(Dataset):
    def __init__(self, images, targets):
        self.images = images   # (N, H, W) float32
        self.targets = targets # (N, 19, 2) float32 [dy, dx]
        self.n = len(self.images)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # (1, H, W)
        img = torch.from_numpy(self.images[idx]).float().unsqueeze(0)
        # (19, 2)
        tgt = torch.from_numpy(self.targets[idx]).float()
        return img, tgt


def train_patchnet(
    dataset_file='dataset_patch_6k.npz',
    epochs=40,
    batch_size=16,
    lr=3e-4,
    model_save_name='patchnet_model_v1.pth',
    beta=1.0,
    warmup_epochs=3
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 75)
    print("   ENTRENAMIENTO PATCHNET (LOCALIZACIÓN GLOBAL DE 19 VÓRTICES)")
    print("=" * 75)
    print(f"Dispositivo activo: {device}")
    if device.type == 'cuda':
        print(f"GPU Detectada: {torch.cuda.get_device_name(0)}")

    inf_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Manejar ruta absoluta o relativa a inferencia/
    if not os.path.isabs(dataset_file):
        dataset_path = os.path.join(inf_dir, dataset_file)
        if not os.path.exists(dataset_path):
            dataset_path = dataset_file  # Intentar ruta local actual
    else:
        dataset_path = dataset_file

    if not os.path.exists(dataset_path):
        print(f"Error: No se encontró el dataset en '{dataset_path}'.")
        sys.exit(1)

    print(f"Cargando dataset desde: {dataset_path}")
    data = np.load(dataset_path)

    # 1. Cargar sets pre-particionados
    train_images = data['train_images']   # (N_train, 512, 512)
    train_targets = data['train_targets'] # (N_train, 19, 2)
    val_images   = data['val_images']     # (N_val, 512, 512)
    val_targets  = data['val_targets']    # (N_val, 19, 2)
    
    in_res = train_images.shape[1]
    num_subap = train_targets.shape[1]

    train_ds = PatchNetDataset(train_images, train_targets)
    val_ds   = PatchNetDataset(val_images, val_targets)

    # pin_memory acelera la transferencia CPU -> GPU
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, 
        num_workers=0, pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, 
        num_workers=0, pin_memory=(device.type == 'cuda')
    )

    print(f"\nMuestras de Entrenamiento: {len(train_ds):,}")
    print(f"Muestras de Validación:    {len(val_ds):,}")
    print(f"Resolución de entrada:     {in_res}x{in_res} px")
    print(f"Subaperturas a predecir:   {num_subap}")
    print(f"Configuración de Hiperparámetros:")
    print(f"  - Épocas: {epochs} | Batch size: {batch_size} | LR inicial: {lr}")
    print(f"  - Optimizador: AdamW (weight_decay=1e-4) | Pérdida: SmoothL1Loss(beta={beta})")
    print(f"  - Scheduler: Warmup ({warmup_epochs} eps) + CosineAnnealingLR\n")

    # 2. Inicializar Modelo PatchNet
    model = PatchNet(in_resolution=in_res, num_subapertures=num_subap).to(device)

    criterion = nn.SmoothL1Loss(beta=beta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Programador con Warmup y Cosine Annealing
    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.2, end_factor=1.0, total_iters=warmup_epochs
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
    best_px_err = float('inf')
    save_path = os.path.join(inf_dir, model_save_name)

    start_time = time.time()
    print("Iniciando optimización en GPU/CPU...\n")

    for epoch in range(1, epochs + 1):
        # --- Fase de Entrenamiento ---
        model.train()
        train_loss = 0.0
        n_train_batches = 0

        for imgs, tgts in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            tgts = tgts.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(imgs) # (B, 19, 2)
            loss = criterion(preds, tgts)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss / max(n_train_batches, 1)

        # --- Fase de Validación ---
        model.eval()
        val_loss = 0.0
        n_val_batches = 0
        euclidean_errors = []

        with torch.no_grad():
            for imgs, tgts in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                tgts = tgts.to(device, non_blocking=True)

                preds = model(imgs)
                loss = criterion(preds, tgts)
                val_loss += loss.item()
                n_val_batches += 1

                # Discrepancia euclidiana en píxeles por subapertura: sqrt(dy^2 + dx^2)
                # preds, tgts: (B, 19, 2) -> diff: (B, 19)
                diff = torch.norm(preds - tgts, dim=-1).cpu().numpy()
                euclidean_errors.append(diff.flatten())

        avg_val_loss = val_loss / max(n_val_batches, 1)
        mean_px_error = float(np.mean(np.concatenate(euclidean_errors)))
        curr_lr = optimizer.param_groups[0]['lr']

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            best_px_err = mean_px_error
            torch.save(model.state_dict(), save_path)
            mark = f"(*) MEJOR (Error medio: {mean_px_error:.2f} px)"
        else:
            mark = f"(Error medio: {mean_px_error:.2f} px)"

        print(f"Época [{epoch:02d}/{epochs:02d}] | LR: {curr_lr:.2e} | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f} | {mark}")

    total_m = (time.time() - start_time) / 60.0
    print("\n" + "=" * 75)
    print(f"Entrenamiento completado en {total_m:.2f} minutos!")
    print(f"Mejor Val Loss: {best_val_loss:.5f} (Error promedio de centrado: {best_px_err:.2f} px)")
    print(f"Pesos óptimos guardados en: '{save_path}'")
    print("=" * 75 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Entrenar PatchNet con dataset empaquetado .npz")
    parser.add_argument('--dataset', type=str, default='dataset_patch_6k.npz', help="Nombre o ruta del .npz")
    parser.add_argument('--epochs',  type=int, default=40, help="Número de épocas (default: 40)")
    parser.add_argument('--batch',   type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument('--lr',      type=float, default=3e-4, help="Learning rate inicial (default: 3e-4)")
    parser.add_argument('--beta',    type=float, default=1.0, help="Parámetro beta de SmoothL1Loss")
    parser.add_argument('--save',    type=str, default='patchnet_model_v1.pth', help="Nombre archivo de pesos guardado")
    args = parser.parse_args()

    train_patchnet(
        dataset_file=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        model_save_name=args.save,
        beta=args.beta
    )
