"""
visualize_dataset.py

Visor rápido de parches y etiquetas Ground Truth de cualquier dataset .npz
(Soporta tanto datasets de Ventana Fija como datasets dinámicos de PatchNet).
Permite ver parches de entrenamiento ('train'), validación ('val') o prueba ('test').

Uso:
    # Ver dataset de parches fijos limpios (el de v15):
    python visualize_dataset.py --dataset inferencia/dataset_patches_128_20k.npz --num 16 --show

    # Ver dataset de parches fijos con ruido:
    python visualize_dataset.py --dataset inferencia/dataset_patches_128_20k_noisy.npz --num 16 --show

    # Ver dataset de PatchNet (10k):
    python visualize_dataset.py --dataset inferencia/dataset_patches_spotnet_vPatchNet_10k.npz --num 16 --show
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

def view_dataset(dataset_path, split="val", num_samples=16, save_png="muestra_dataset.png", show=False):
    if not os.path.exists(dataset_path):
        print(f"Error: No se encontró el archivo '{dataset_path}'")
        return

    print(f"\nAbriendo dataset: {dataset_path} ...")
    
    # 1. Inspeccionar claves con zipfile (sin cargar nada en memoria)
    import zipfile
    with zipfile.ZipFile(dataset_path, 'r') as z:
        all_files = [f.replace('.npy', '') for f in z.namelist()]
        print("Claves disponibles:", all_files)

        # Buscar clave de parches
        patch_candidates = [f"{split}_patches", f"patches_{split}", f"val_patches", f"test_patches", f"train_patches"]
        chosen_split = None
        for cand in patch_candidates:
            if cand in all_files:
                chosen_split = cand
                break
                
        if chosen_split is None:
            print("No se encontró partición compatible.")
            return

        tgt_key = chosen_split.replace('_patches', '_targets')
        print(f"Leyendo '{chosen_split}' (usando partición ligera para evitar saturación de RAM)...")

        # Leer targets
        targets = None
        if f"{tgt_key}.npy" in z.namelist():
            with z.open(f"{tgt_key}.npy") as f:
                targets = np.lib.format.read_array(f)

        # Leer parches de forma segura
        with z.open(f"{chosen_split}.npy") as f:
            patches = np.lib.format.read_array(f)

    total = len(patches)
    patch_shape = patches[0].shape
    print(f"Cargados {total:,} parches de dimensión {patch_shape}")

    # Seleccionar muestras espaciadas a lo largo de los datos
    indices = np.linspace(0, total - 1, num_samples, dtype=int)

    cols = int(np.ceil(np.sqrt(num_samples)))
    rows = int(np.ceil(num_samples / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.8), dpi=120)
    fig.patch.set_facecolor('#0f172a')
    axes = np.array(axes).reshape(-1)

    for i, idx in enumerate(indices):
        ax = axes[i]
        patch = patches[idx]
        
        # Visualizar en escala de grises
        ax.imshow(patch, cmap='gray', origin='upper')
        
        # Marcar centro del parche geométrico (64, 64) en amarillo sutil
        cy, cx = patch_shape[0] / 2.0, patch_shape[1] / 2.0
        ax.axhline(cy, color='#eab308', linestyle=':', linewidth=0.6, alpha=0.6)
        ax.axvline(cx, color='#eab308', linestyle=':', linewidth=0.6, alpha=0.6)

        # Marcar centroide Ground Truth en cruz roja '+'
        if targets is not None:
            tgt = targets[idx]  # [y_local, x_local]
            ax.scatter(tgt[1], tgt[0], color='#ef4444', s=45, marker='+', linewidths=1.6, label='Centroide GT')
            # Calcular cuánto se desplazó respecto al centro del parche
            dy = tgt[0] - cy
            dx = tgt[1] - cx
            dist = np.sqrt(dy**2 + dx**2)
            ax.set_title(f"#{idx} | Desplaz: {dist:.1f} px", color='#38bdf8', fontsize=8)
        else:
            ax.set_title(f"Parche #{idx}", color='#38bdf8', fontsize=9)

        ax.axis('off')

    # Ocultar casillas sobrantes
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    base_name = os.path.basename(dataset_path)
    plt.suptitle(f"Muestra de Parches: {base_name} ({split.upper()})\n[Centro Amarillo: (64,64) | Cruz Roja: Centroide Real]", color='#f8fafc', fontsize=11, y=0.99)
    plt.tight_layout()

    plt.savefig(save_png, dpi=200, facecolor=fig.get_facecolor(), edgecolor='none')
    print(f"Imagen guardada en: '{save_png}'")

    if show:
        plt.show()
    plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visor de Parches .NPZ para SpotNet")
    parser.add_argument('--dataset', type=str, default='inferencia/dataset_patches_128_20k.npz',
                        help="Ruta al archivo .npz a visualizar")
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'test'],
                        help="Partición a visualizar ('val', 'test', 'train')")
    parser.add_argument('--num', type=int, default=16,
                        help="Número de parches a graficar (ej. 16, 25)")
    parser.add_argument('--out', type=str, default='muestra_dataset.png',
                        help="Nombre del PNG de salida")
    parser.add_argument('--show', action='store_true',
                        help="Mostrar ventana interactiva")
    args = parser.parse_args()

    view_dataset(
        dataset_path=args.dataset,
        split=args.split,
        num_samples=args.num,
        save_png=args.out,
        show=args.show
    )

