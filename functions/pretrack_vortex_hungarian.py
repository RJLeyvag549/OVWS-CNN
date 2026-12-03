"""
functions/pretrack_vortex_hungarian.py

Módulo de Pre-Tracking Dinámico y Asignación Topológica Biyectiva (Propuesta 1)
para el Sensor de Frente de Onda de Vórtice Óptico (OVWS, l=1).

Implementa la búsqueda morfológica exacta del vórtice:
"Un punto de mínima luminosidad (pozo oscuro central) rodeado por una corona de luz brillante".

Pipeline:
1. Plantilla Anular Morfológica (Correlación con núcleo oscuro negativo y anillo brillante positivo).
2. Detección de picos de correlación (máximos regionales acotados por separación entre subaperturas).
3. Compensación del Tip/Tilt medio global.
4. Algoritmo Húngaro (linear_sum_assignment) para asignación unívoca y biyectiva #1..#19.
5. Devuelve las coordenadas dinámicas exactas para centrar los parches locales de SpotNet/CoG.
"""

import numpy as np
import scipy.ndimage as ndi
from scipy.optimize import linear_sum_assignment


def _create_vortex_ring_kernel(expected_radius=18):
    """
    Construye una plantilla (kernel) circular normalizada diseñada específicamente
    para responder al patrón de un vórtice óptico l=1:
    - Centro (pozo oscuro central r < 7 px): valores fuertemente negativos.
    - Anillo (corona de luz brillante 10 <= r <= 24 px): valores positivos.
    - Media total cero: respuesta nula en zonas planas oscuras o uniformemente brillantes.
    """
    half_k = int(expected_radius * 1.5)
    r_grid = np.arange(-half_k, half_k + 1)
    Yk, Xk = np.meshgrid(r_grid, r_grid)
    Rk = np.sqrt(Xk**2 + Yk**2)

    kernel = np.zeros_like(Rk, dtype=float)
    r_inner = expected_radius * 0.40   # radio del núcleo oscuro
    r_ring_min = expected_radius * 0.55
    r_ring_max = expected_radius * 1.35

    # Corona brillante
    kernel[(Rk >= r_ring_min) & (Rk <= r_ring_max)] = 1.0
    # Pozo oscuro de luz nula (penalización negativa fuerte)
    kernel[Rk <= r_inner] = -2.5

    # Normalizar para media cero (invarianza al brillo de fondo)
    kernel = kernel - np.mean(kernel)
    kernel_std = np.std(kernel)
    if kernel_std > 0:
        kernel = kernel / kernel_std

    return kernel


def pretrack_vortex_hungarian(If, ref_centroids, expected_radius=18, search_margin=180):
    """
    Localiza preliminarmente las 19 manchas de vórtice desplazadas en la imagen global
    buscando específicamente "pozos oscuros rodeados por coronas brillantes", y las asocia
    unívocamente a los índices de subapertura correspondientes (1 a 19) mediante el Algoritmo Húngaro.

    Parámetros:
        If (np.ndarray): Imagen de intensidad global en el plano de Fourier (Ny_pad x Nx_pad).
        ref_centroids (np.ndarray): Coordenadas de referencia nominales [row (y), col (x)] de tamaño (19, 2).
        expected_radius (int): Radio aproximado del anillo de vórtice en píxeles (default: 18 px).
        search_margin (int): Margen en píxeles alrededor de la zona de subaperturas para acotar la búsqueda.

    Retorna:
        dynamic_centers (np.ndarray): Coordenadas estimadas [row (y), col (x)] de tamaño (19, 2),
                                     ordenadas del 1 al 19 para centrar los parches locales.
        candidates_global (np.ndarray): Nube de puntos detectados brutos (K x 2).
        global_tilt (np.ndarray): Vector [dy, dx] del desplazamiento medio global (Tip/Tilt compensado).
    """
    Npup = len(ref_centroids)

    # 1. Delimitar la Región de Interés (ROI) donde viven las subaperturas
    min_y = max(0, int(np.min(ref_centroids[:, 0]) - search_margin))
    max_y = min(If.shape[0], int(np.max(ref_centroids[:, 0]) + search_margin))
    min_x = max(0, int(np.min(ref_centroids[:, 1]) - search_margin))
    max_x = min(If.shape[1], int(np.max(ref_centroids[:, 1]) + search_margin))

    I_roi = If[min_y:max_y, min_x:max_x].copy()
    I_roi = np.maximum(I_roi, 0.0)

    # 2. Correlación morfológica con la plantilla de "agujero oscuro rodeado de corona de luz"
    vortex_kernel = _create_vortex_ring_kernel(expected_radius=expected_radius)
    # Suavizado previo mínimo para filtrar ruido de detector a nivel de 1 pixel
    I_smooth = ndi.gaussian_filter(I_roi, sigma=1.0)
    response = ndi.correlate(I_smooth, vortex_kernel)
    response = np.maximum(response, 0.0)

    # 3. Detección de picos locales de correlación
    # Separación mínima adaptativa: si la aberración deforma los anillos, reducimos el footprint
    footprint_size = int(expected_radius * 2.8)
    neighborhood = np.ones((footprint_size, footprint_size), dtype=bool)

    local_max = (response == ndi.maximum_filter(response, footprint=neighborhood))
    max_val = np.max(response) if np.max(response) > 0 else 1.0
    thresh = 0.05 * max_val
    local_max = local_max & (response > thresh)

    peak_coords = np.argwhere(local_max)

    # Si por aberración extrema o asimetría se detectaron menos de 19 picos,
    # explorar umbrales más sensibles progresivamente (0.02, 0.005, 0.001)
    if len(peak_coords) < Npup:
        for th_mult in [0.02, 0.005, 0.001]:
            thresh = th_mult * max_val
            l_max = (response == ndi.maximum_filter(response, footprint=neighborhood)) & (response > thresh)
            p_coords = np.argwhere(l_max)
            if len(p_coords) >= Npup:
                peak_coords = p_coords
                break
        if len(peak_coords) < Npup:
            # Fallback final reduciendo footprint si dos vórtices están muy juntos
            footprint_small = int(expected_radius * 1.8)
            nh_small = np.ones((footprint_small, footprint_small), dtype=bool)
            l_max = (response == ndi.maximum_filter(response, footprint=nh_small)) & (response > 0.001 * max_val)
            peak_coords = np.argwhere(l_max)

    # Convertir a coordenadas globales en la imagen
    if len(peak_coords) > 0:
        candidates_global = peak_coords.astype(float) + np.array([min_y, min_x], dtype=float)
    else:
        return ref_centroids.copy(), ref_centroids.copy(), np.zeros(2)

    # Si hay candidatos extra por ruido periférico, conservar los N más correlacionados
    if len(candidates_global) > Npup:
        scores = response[peak_coords[:, 0], peak_coords[:, 1]]
        top_indices = np.argsort(scores)[::-1][:Npup]
        candidates_global = candidates_global[top_indices]

    # 4. Compensar el Tip/Tilt global medio
    mean_cand = np.mean(candidates_global, axis=0)
    mean_ref  = np.mean(ref_centroids, axis=0)
    global_tilt = mean_cand - mean_ref

    ref_shifted = ref_centroids + global_tilt

    # 5. Algoritmo Húngaro (Asignación Óptima Biyectiva 1 a 1)
    # Matriz de costo Euclidiana C_ij = || ref_shifted_i - candidate_j ||^2
    diff = ref_shifted[:, np.newaxis, :] - candidates_global[np.newaxis, :, :]
    cost_matrix = np.sum(diff**2, axis=-1)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Si se tienen al menos 19 candidatos, asignación completa sin dejar huecos
    dynamic_centers = ref_centroids.copy()
    for subap_idx, cand_idx in zip(row_ind, col_ind):
        if cand_idx < len(candidates_global):
            dynamic_centers[subap_idx] = candidates_global[cand_idx]

    return dynamic_centers, candidates_global, global_tilt
