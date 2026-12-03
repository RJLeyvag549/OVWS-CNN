import os
import sys
import argparse
import torch

try:
    from inferencia.model_spotnet import SpotNet
except ImportError:
    SpotNet = None
from inferencia.model_spotnet_5C import SpotNet5C


def load_spotnet_cli(default_model='spotnet_model_v14.pth', base_dir=None):
    """
    Parsea los argumentos de la línea de comandos (CLI) y carga el modelo SpotNet
    en modo evaluación, detectando automáticamente la arquitectura y el tamaño de parche.

    Parámetros:
        default_model (str): Nombre por defecto del archivo de pesos (.pth).
        base_dir (str, opcional): Directorio raíz del proyecto para resolver rutas relativas.

    Retorna:
        model (torch.nn.Module): Modelo cargado y configurado en model.eval().
        patch_size (int): Tamaño del parche (64 o 128 píxeles).
        device (torch.device): Dispositivo activo ('cuda' o 'cpu').
        model_label (str): Nombre del modelo sin extensión (para títulos y leyendas).
        show_interactive (bool): Si el usuario pasó la bandera --show.
    """
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

    parser = argparse.ArgumentParser(description="Carga y configuración de modelos SpotNet")
    parser.add_argument('--model_file', type=str, default=default_model,
                        help="Archivo del modelo SpotNet a evaluar (.pth)")
    parser.add_argument('--patch_size', type=int, default=None,
                        help="Tamaño del parche (default: auto, 128 o 64 segun modelo)")
    parser.add_argument('--show', action='store_true',
                        help="Mostrar ventanas interactivas de matplotlib")
    cli_args, _ = parser.parse_known_args()

    model_filename = cli_args.model_file
    model_label = os.path.splitext(os.path.basename(model_filename))[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Búsqueda flexible de la ruta del modelo
    if os.path.isabs(model_filename):
        model_path = model_filename
    else:
        # Buscar en inferencia/, luego en inferencia/models/, luego en la raíz
        candidates = [
            os.path.join(base_dir, 'inferencia', model_filename),
            os.path.join(base_dir, 'inferencia', 'models', model_filename),
            os.path.join(base_dir, model_filename),
        ]
        model_path = next((p for p in candidates if os.path.exists(p)), None)

    if model_path is None or not os.path.exists(model_path):
        print(f"Error: Modelo '{model_filename}' no encontrado en ninguna ruta conocida.")
        sys.exit(1)

    print(f"Dispositivo activo: {device}")
    print(f"Cargando modelo SpotNet desde: '{os.path.basename(model_path)}'...")

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    has_conv5 = any(k.startswith('conv5') for k in state_dict.keys())

    # Determinar patch_size si no fue forzado manualmente
    if cli_args.patch_size is not None:
        patch_size = cli_args.patch_size
    else:
        patch_size = 64 if "64" in os.path.basename(model_path) else 128

    # Instanciar arquitectura correspondiente
    if has_conv5:
        model = SpotNet5C(patch_size=patch_size).to(device)
    else:
        model = SpotNet(patch_size=patch_size).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    return model, patch_size, device, model_label, cli_args.show
