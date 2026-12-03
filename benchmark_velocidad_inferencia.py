"""
benchmark_velocidad_inferencia.py

Banco de pruebas de latencia y velocidad de cómputo del sensor OVWS:
Compara el tiempo de cálculo utilizando directamente las funciones oficiales de codes-py:
  1. functions.subaperture_grating_phase (Generación de máscara de fase y frecuencias espaciales)
  2. functions.propagate_fourier_plane (Propagación óptica FFT 2D hacia el detector)
  3. functions.locate_weighted_centroids (Estimación por momentos CoG clásico)
  4. functions.pretrack_vortex_patchnet (Pre-seguimiento holístico global PatchNet: 512x512 -> 38 coords)
  5. functions.locate_spotnet_centroids (Estimación subpíxel local SpotNet-5C v25)
  6. Pipeline completo acoplado en dos etapas: PatchNet (Global) + SpotNet-5C (Local)
"""

import os
import sys
import time
import numpy as np
import torch

# Asegurar path base
base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.locate_spotnet_centroids import locate_spotnet_centroids
from functions.pretrack_vortex_patchnet import load_patchnet_model, pretrack_vortex_patchnet
from inferencia.model_spotnet_5C import SpotNet5C
from inferencia.model_patchnet import PatchNet


def cargar_parametros_referencia():
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if os.path.exists(ref_file):
        data = np.load(ref_file)
        cx_list     = data['cx_list']
        cy_list     = data['cy_list']
        idx_central = int(data['idx_central'])
        Nsq         = int(data['Nsq'])
        px          = float(data['px'])
        py          = float(data['py'])
        nx          = float(data['nx'])
        ny          = float(data['ny'])
        s           = float(data['s'])
        l           = int(data['l']) if 'l' in data else 1
        R           = int(data['R'])
        pad_factor  = float(data['pad_factor']) if 'pad_factor' in data else 2.0
        win         = int(data['win']) if 'win' in data else 64
        ax_list     = data['ax_list']
        ay_list     = data['ay_list']
        ref_centroids = data['ref_centroids'] if 'ref_centroids' in data else None
        Nx_pad      = int(data['Nx_pad']) if 'Nx_pad' in data else int(Nsq * pad_factor)
        Ny_pad      = int(data['Ny_pad']) if 'Ny_pad' in data else int(Nsq * pad_factor)
    else:
        # Valores nominales de contingencia
        Nsq = 1080
        R = 108
        idx_central = 0
        px, py = 8.0, 8.0
        nx, ny = 0.0, 0.0
        s = 0.0016
        l = 1
        pad_factor = 2.0
        win = 64
        np.random.seed(42)
        cx_list = np.random.uniform(-400, 400, 19)
        cy_list = np.random.uniform(-400, 400, 19)
        ax_list = np.random.uniform(-0.1, 0.1, 19)
        ay_list = np.random.uniform(-0.1, 0.1, 19)
        Nx_pad, Ny_pad = int(Nsq * pad_factor), int(Nsq * pad_factor)
        ref_centroids = np.column_stack([ay_list * Ny_pad + Ny_pad // 2, ax_list * Nx_pad + Nx_pad // 2])

    if ref_centroids is None:
        ref_centroids = np.column_stack([ay_list * Ny_pad + Ny_pad // 2, ax_list * Nx_pad + Nx_pad // 2])

    return {
        'cx_list': cx_list, 'cy_list': cy_list, 'idx_central': idx_central,
        'Nsq': Nsq, 'px': px, 'py': py, 'nx': nx, 'ny': ny, 's': s, 'l': l, 'R': R,
        'pad_factor': pad_factor, 'win': win, 'ax_list': ax_list, 'ay_list': ay_list,
        'ref_centroids': ref_centroids, 'Nx_pad': Nx_pad, 'Ny_pad': Ny_pad
    }


def buscar_modelo_spotnet():
    candidatos = [
        os.path.join(base_dir, "modelos", "spotnet_model_v25.pth"),
        os.path.join(base_dir, "inferencia", "spotnet_model_v25.pth"),
        os.path.join(base_dir, "inferencia", "spotnet_model_v15.pth"),
        os.path.join(base_dir, "modelos", "spotnet_model_v15.pth")
    ]
    for c in candidatos:
        if os.path.exists(c):
            return c
    return None


def main():
    print("=" * 82)
    print(" BANCO DE PRUEBAS DEL SENSOR OVWS: LATENCIA Y TIEMPO DE EJECUCIÓN")
    print(" Medición independiente: Física, CoG, PatchNet (Global) y SpotNet-5C (Local)")
    print("=" * 82)

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    print(f"Dispositivo de cálculo: {device_str.upper()}")
    if device.type == 'cuda':
        print(f"GPU detectada: {torch.cuda.get_device_name(0)}")

    p = cargar_parametros_referencia()
    Npup = len(p['cx_list'])
    patch_size = 128
    print(f"Configuración: {Npup} subaperturas | Dimensión Malla Pupila: {p['Nsq']}x{p['Nsq']} px")
    print(f"Dimensión detector FFT (pad={p['pad_factor']}): {p['Ny_pad']}x{p['Nx_pad']} px | CoG win: {p['win']} px")

    # Malla de coordenadas cartesianas para la pupila
    x = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    y = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    X, Y = np.meshgrid(x, y)

    # 1. Cargar SpotNet-5C
    model_spotnet_path = buscar_modelo_spotnet()
    print(f"Pesos SpotNet-5C: {os.path.basename(model_spotnet_path) if model_spotnet_path else 'Inicializado'}")
    model_spotnet_gpu = SpotNet5C().to(device)
    if model_spotnet_path:
        ckpt = torch.load(model_spotnet_path, map_location=device)
        state_dict = ckpt.get('model_state_dict', ckpt)
        model_spotnet_gpu.load_state_dict(state_dict)
    model_spotnet_gpu.eval()

    # 2. Cargar PatchNet
    patchnet_weights = os.path.join(base_dir, 'inferencia', 'patchnet_model_v1.pth')
    dataset_meta = os.path.join(base_dir, 'inferencia', 'dataset_patch_6k.npz')
    has_patchnet = os.path.exists(patchnet_weights)
    if has_patchnet:
        try:
            model_patchnet, crop_box = load_patchnet_model(patchnet_weights, dataset_meta, device=device_str)
            print(f"Pesos PatchNet:   {os.path.basename(patchnet_weights)} (Cargado en {device_str.upper()})")
        except Exception as e:
            print(f"Aviso al cargar PatchNet: {e}")
            model_patchnet = PatchNet(in_resolution=512, num_subapertures=19).to(device).eval()
            crop_box = None
    else:
        print("Pesos PatchNet:   No encontrados en disco. Inicializando arquitectura pura PatchNet...")
        model_patchnet = PatchNet(in_resolution=512, num_subapertures=19).to(device).eval()
        crop_box = None

    print("\nIniciando mediciones con sincronización...")

    # -------------------------------------------------------------------------
    # A. functions.subaperture_grating_phase
    # -------------------------------------------------------------------------
    for _ in range(5):
        phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
            X, Y, p['cx_list'], p['cy_list'], p['idx_central'],
            p['R'], p['nx'], p['ny'], p['s'], p['px'], p['py'], p['l']
        )
    iters_phase = 20
    t0 = time.perf_counter()
    for _ in range(iters_phase):
        phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
            X, Y, p['cx_list'], p['cy_list'], p['idx_central'],
            p['R'], p['nx'], p['ny'], p['s'], p['px'], p['py'], p['l']
        )
    t1 = time.perf_counter()
    lat_grating_phase = ((t1 - t0) / iters_phase) * 1000.0

    # Campo complejo incidente en la pupila
    Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))

    # -------------------------------------------------------------------------
    # B. functions.propagate_fourier_plane (FFT 2D Fraunhofer)
    # -------------------------------------------------------------------------
    for _ in range(2):
        If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, p['pad_factor'])
    iters_prop = 10
    t0 = time.perf_counter()
    for _ in range(iters_prop):
        If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, p['pad_factor'])
    t1 = time.perf_counter()
    lat_fourier_prop = ((t1 - t0) / iters_prop) * 1000.0

    # -------------------------------------------------------------------------
    # C. functions.locate_weighted_centroids (CoG clásico en CPU)
    # -------------------------------------------------------------------------
    for _ in range(20):
        _ = locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, p['win'])
    iters_cog = 100
    t0 = time.perf_counter()
    for _ in range(iters_cog):
        _ = locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, p['win'])
    t1 = time.perf_counter()
    lat_cog = ((t1 - t0) / iters_cog) * 1000.0

    # -------------------------------------------------------------------------
    # D. functions.pretrack_vortex_patchnet (Pre-tracking Global en GPU)
    # -------------------------------------------------------------------------
    # Warmup
    for _ in range(15):
        dynamic_centers, _ = pretrack_vortex_patchnet(If, p['ref_centroids'], model=model_patchnet, crop_box=crop_box, device=device_str)
        if device.type == 'cuda':
            torch.cuda.synchronize()

    iters_patchnet = 100
    t0_pn = time.perf_counter()
    for _ in range(iters_patchnet):
        dynamic_centers, _ = pretrack_vortex_patchnet(If, p['ref_centroids'], model=model_patchnet, crop_box=crop_box, device=device_str)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t1_pn = time.perf_counter()
    lat_patchnet_total = ((t1_pn - t0_pn) / iters_patchnet) * 1000.0

    # Sub-medición: Solo el Forward Pass puro de PatchNet en GPU (Tensor 1x3x512x512 en VRAM)
    if device.type == 'cuda':
        dummy_patchnet_in = torch.randn(1, 3, 512, 512, device=device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(20):
            with torch.no_grad():
                _ = model_patchnet(dummy_patchnet_in)
            torch.cuda.synchronize()

        start_ev.record()
        for _ in range(200):
            with torch.no_grad():
                _ = model_patchnet(dummy_patchnet_in)
        end_ev.record()
        torch.cuda.synchronize()
        lat_patchnet_forward = start_ev.elapsed_time(end_ev) / 200.0
    else:
        lat_patchnet_forward = 0.0

    # -------------------------------------------------------------------------
    # E. functions.locate_spotnet_centroids (SpotNet-5C en GPU)
    # -------------------------------------------------------------------------
    if device.type == 'cuda':
        for _ in range(20):
            _ = locate_spotnet_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, patch_size, model_spotnet_gpu, device)
            torch.cuda.synchronize()

        iters_spot_gpu = 150
        t0_wall = time.perf_counter()
        for _ in range(iters_spot_gpu):
            _ = locate_spotnet_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, patch_size, model_spotnet_gpu, device)
        torch.cuda.synchronize()
        t1_wall = time.perf_counter()
        lat_spot_gpu_total = ((t1_wall - t0_wall) / iters_spot_gpu) * 1000.0

        # Sub-medición: Solo Forward Pass puro de SpotNet en GPU (Tensor 19x1x128x128 en VRAM)
        dummy_tensor = torch.randn(Npup, 1, patch_size, patch_size, device=device)
        for _ in range(30):
            with torch.no_grad():
                _ = model_spotnet_gpu(dummy_tensor)
            torch.cuda.synchronize()

        start_ev.record()
        for _ in range(300):
            with torch.no_grad():
                _ = model_spotnet_gpu(dummy_tensor)
        end_ev.record()
        torch.cuda.synchronize()
        lat_spot_forward = start_ev.elapsed_time(end_ev) / 300.0
    else:
        lat_spot_gpu_total = 0.0
        lat_spot_forward = 0.0

    # -------------------------------------------------------------------------
    # F. Pipeline Completo Acoplado: PatchNet (Pre-track) + SpotNet (Subpíxel)
    # -------------------------------------------------------------------------
    if device.type == 'cuda':
        for _ in range(10):
            dyn_c, _ = pretrack_vortex_patchnet(If, p['ref_centroids'], model=model_patchnet, crop_box=crop_box, device=device_str)
            _ = locate_spotnet_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, patch_size, model_spotnet_gpu, device, override_centers=dyn_c)
            torch.cuda.synchronize()

        iters_pipeline = 100
        t0_pipe = time.perf_counter()
        for _ in range(iters_pipeline):
            dyn_c, _ = pretrack_vortex_patchnet(If, p['ref_centroids'], model=model_patchnet, crop_box=crop_box, device=device_str)
            _ = locate_spotnet_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, patch_size, model_spotnet_gpu, device, override_centers=dyn_c)
        torch.cuda.synchronize()
        t1_pipe = time.perf_counter()
        lat_pipeline = ((t1_pipe - t0_pipe) / iters_pipeline) * 1000.0
    else:
        lat_pipeline = 0.0

    # -------------------------------------------------------------------------
    # Presentación Consolidada
    # -------------------------------------------------------------------------
    print("\n" + "=" * 82)
    print(" RESULTADOS CONSOLIDADOS POR ETAPA Y FUNCIÓN (19 SUBAPERTURAS)")
    print("=" * 82)
    print(f" {'Módulo / Función en codes-py':<46} | {'Latencia Media':<15} | {'Frecuencia':<10}")
    print("-" * 82)
    print(f" {'1. subaperture_grating_phase (SLM Mask)':<46} | {lat_grating_phase:6.2f} ms       | {1000.0/lat_grating_phase:6.1f} Hz")
    print(f" {'2. propagate_fourier_plane (FFT2 CPU)':<46} | {lat_fourier_prop:6.2f} ms       | {1000.0/lat_fourier_prop:6.1f} Hz")
    print(f" {'3. locate_weighted_centroids (CoG clásico)':<46} | {lat_cog:6.2f} ms       | {1000.0/lat_cog:6.1f} Hz")
    print("-" * 82)
    if device.type == 'cuda':
        print(f" {'4. pretrack_vortex_patchnet (Global Total)':<46} | {lat_patchnet_total:6.2f} ms       | {1000.0/lat_patchnet_total:6.1f} Hz")
        print(f"    └─ Inferencia CNN PatchNet Pura (CUDA Event):| {lat_patchnet_forward:6.2f} ms       | {1000.0/lat_patchnet_forward:6.1f} Hz")
        print(f" {'5. locate_spotnet_centroids (SpotNet-5C Total)':<46} | {lat_spot_gpu_total:6.2f} ms       | {1000.0/lat_spot_gpu_total:6.1f} Hz")
        print(f"    └─ Inferencia CNN SpotNet Pura (CUDA Event): | {lat_spot_forward:6.2f} ms       | {1000.0/lat_spot_forward:6.1f} Hz")
        print("-" * 82)
        print(f" {'6. PIPELINE TOTAL ACOPLADO (PatchNet + SpotNet)':<46} | {lat_pipeline:6.2f} ms       | {1000.0/lat_pipeline:6.1f} Hz")
    print("=" * 82)

    print("\n[RESUMEN COMPARATIVO PARA LA SECCIÓN 4.4 Y 4.5 DE LA TESIS]:")
    print(f" * Pre-seguimiento Global (PatchNet):            {lat_patchnet_total:.2f} ms (Inferencia CNN pura: {lat_patchnet_forward:.2f} ms)")
    print(f" * Estimación Subpíxel Local (SpotNet-5C):        {lat_spot_gpu_total:.2f} ms (Inferencia CNN pura: {lat_spot_forward:.2f} ms)")
    print(f" * Pipeline Completo Acoplado en GPU:             {lat_pipeline:.2f} ms  -->  {1000.0/lat_pipeline:.1f} FPS")
    print(f" * CoG Tradicional (sin inmunidad a colisiones):  {lat_cog:.2f} ms")
    print("=" * 82)


if __name__ == '__main__':
    main()
