"""
scripts/test_optimal_resolution.py

Evalúa matemáticamente la preservación del vórtice (radio de la corona y pozo oscuro)
en función de diferentes resoluciones de entrada (128, 256, 384, 512, 768 px)
sobre la zona activa del plano de Fourier.
"""

import os
import sys
import numpy as np
import scipy.ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

def analyze_vortex_resolution():
    ref_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'ref_data.npz')
    if not os.path.exists(ref_file):
        print("Error: ref_data.npz no encontrado.")
        return

    data = np.load(ref_file)
    ref_centroids = data['ref_centroids']

    # Zona activa nativa
    margin = 220
    min_y = max(0, int(np.min(ref_centroids[:, 0]) - margin))
    max_y = int(np.max(ref_centroids[:, 0]) + margin)
    roi_size_native = max_y - min_y  # ~1000 px

    # Medidas físicas del vórtice en escala nativa
    r_ring_native = 18.0   # radio del anillo en px
    r_core_native = 7.0    # radio del pozo oscuro en px
    dist_sep_native = 171.0  # distancia entre subaperturas

    test_resolutions = [128, 256, 384, 512, 640, 768]

    print("=" * 80)
    print(f"ANÁLISIS DE PRESERVACIÓN ESPACIAL DEL VÓRTICE (Zona Activa Nativa: ~{roi_size_native}x{roi_size_native} px)")
    print("=" * 80)
    print(f"{'Resolución':<12} | {'Radio Anillo (px)':<18} | {'Radio Pozo Oscuro (px)':<22} | {'Separación Subap (px)':<20} | {'Diagnóstico'}")
    print("-" * 80)

    for res in test_resolutions:
        scale = res / roi_size_native
        r_ring = r_ring_native * scale
        r_core = r_core_native * scale
        sep = dist_sep_native * scale

        if r_core < 1.5:
            diag = "CRÍTICO (Pozo oscuro colapsa <1.5 px, inviable)"
        elif r_core < 3.0:
            diag = "LÍMITE (Pozo borroso ante ruido)"
        elif r_core <= 5.5:
            diag = "ÓPTIMO (Pozo nítido, excelente balance VRAM/precisión)"
        else:
            diag = "SOBREDIMENSIONADO (Más cómputo sin ganancia)"

        print(f"{res:<12} | {r_ring:<18.2f} | {r_core:<22.2f} | {sep:<20.2f} | {diag}")

    print("=" * 80)

if __name__ == '__main__':
    analyze_vortex_resolution()

