"""Inspecciona pesos PyTorch y metadatos de checkpoints sin cargar modelos."""

import argparse
from pathlib import Path

import torch


METADATA_KEYS = ("epoch", "best_loss", "val_loss", "train_loss", "best_rmse")
BASE_DIR = Path(__file__).resolve().parent


def resolve_path(path):
    candidate = Path(path)
    return candidate if candidate.is_absolute() else BASE_DIR / candidate


def find_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return None

    if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint

    for key in ("state_dict", "model_state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value and all(
            torch.is_tensor(tensor) for tensor in value.values()
        ):
            return value

    return None


def inspect_checkpoint(label, path):
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    print(f"=== {label} ===")
    print(f"Archivo: {path}")

    if not isinstance(checkpoint, dict):
        print(f"Contenido: {type(checkpoint).__name__}; no es un diccionario.")
        return

    print("Claves guardadas:", list(checkpoint.keys()))
    for key in METADATA_KEYS:
        if key in checkpoint:
            value = checkpoint[key]
            if isinstance(value, (list, tuple)):
                value = value[-5:]
            print(f"  {key}: {value}")

    state_dict = find_state_dict(checkpoint)
    if state_dict is None:
        print("No se detectó un state_dict de tensores en el nivel principal.")
        return

    tensor_count = len(state_dict)
    parameter_count = sum(tensor.numel() for tensor in state_dict.values())
    print(f"Pesos (state_dict): {tensor_count} tensores, {parameter_count:,} valores")
    for key, tensor in state_dict.items():
        print(f"  {key}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")


def main():
    parser = argparse.ArgumentParser(
        description="Inspecciona metadatos y tensores guardados en checkpoints .pth."
    )
    parser.add_argument(
        "--patchnet",
        default="patchnet_model_v1.pth",
        help="Checkpoint PatchNet (ruta relativa a inferencia/ o absoluta).",
    )
    parser.add_argument(
        "--spotnet",
        default="spotnet_model_v25.pth",
        help="Checkpoint SpotNet-v25 (ruta relativa a inferencia/ o absoluta).",
    )
    args = parser.parse_args()

    inspect_checkpoint("PatchNet", resolve_path(args.patchnet))
    inspect_checkpoint("SpotNet-v25", resolve_path(args.spotnet))


if __name__ == "__main__":
    main()
