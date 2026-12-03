"""
scripts/generar_graficos_linealidad_v25_vs_cog.py

Generador Completo de Curvas de Linealidad y Rango Dinámico (Modo por Modo Z2 a Z10):
  - Evalúa TODOS los modos de Zernike (Z2 hasta Z10 sin excepción ni favoritismo).
  - Selección de un único modelo SpotNet vía CLI (--model spotnet_model_v25.pth).
  - Por defecto evalúa CoG vs SpotNet-v25.
  - Genera 4 imágenes (sin línea λ/14):
      1. 'grafico_barras_linealidad_con_patchnet.png'  : Barras W_RMS CON PatchNet.
      2. 'grafico_mosaico_linealidad_con_patchnet.png' : Mosaico 3x3 de curvas CON PatchNet.
      3. 'grafico_barras_linealidad_sin_patchnet.png'  : Barras W_RMS SIN PatchNet.
      4. 'grafico_mosaico_linealidad_sin_patchnet.png' : Mosaico 3x3 de curvas SIN PatchNet.
  - Basado fielmente en el pipeline de simulate_measurement_compare y benchmark_campeonato_modelos
    (Física Fraunhofer -> PatchNet Dinámico -> CoG / SpotNet -> Reconstrucción Modal SVD).
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.locate_spotnet_centroids import locate_spotnet_centroids
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_derivatives_cartesian,
    zernike_noll_basis
)
from functions.rms_phase_error import rms_phase_error
from inferencia.model_spotnet_5C import SpotNet5C


# Especificación exhaustiva de los 9 modos de Zernike con sus rangos de amplitud
# Orden 1 (Tip/Tilt): 1.00λ | Orden 2 (Defocus/Astigmatismo): 0.80λ | Orden 3 (Comas/Trefoils): 0.40λ
MODOS_EXHAUSTIVOS = [
    {"mode": 2,  "sym": "Z2",  "name": "Tip X",          "suave": 1.0, "rango": np.linspace(0.2, 3.5, 7)},
    {"mode": 3,  "sym": "Z3",  "name": "Tilt Y",         "suave": 1.0, "rango": np.linspace(0.2, 3.5, 7)},
    {"mode": 4,  "sym": "Z4",  "name": "Defocus",        "suave": 0.8, "rango": np.linspace(0.2, 2.5, 7)},
    {"mode": 5,  "sym": "Z5",  "name": "Astig. Obl.",    "suave": 0.8, "rango": np.linspace(0.2, 2.2, 7)},
    {"mode": 6,  "sym": "Z6",  "name": "Astig. Vert.",   "suave": 0.8, "rango": np.linspace(0.2, 2.2, 7)},
    {"mode": 7,  "sym": "Z7",  "name": "Coma Horiz.",    "suave": 0.4, "rango": np.linspace(0.1, 1.4, 7)},
    {"mode": 8,  "sym": "Z8",  "name": "Coma Vert.",     "suave": 0.4, "rango": np.linspace(0.1, 1.4, 7)},
    {"mode": 9,  "sym": "Z9",  "name": "Trefoil Obl.",   "suave": 0.4, "rango": np.linspace(0.1, 1.4, 7)},
    {"mode": 10, "sym": "Z10", "name": "Trefoil Vert.",  "suave": 0.4, "rango": np.linspace(0.1, 1.4, 7)},
]


def cargar_referencias():
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    data = np.load(ref_file)
    return {
        'ref_centroids': data['ref_centroids'],
        'cx_list': data['cx_list'],
        'cy_list': data['cy_list'],
        'idx_central': int(data['idx_central']),
        'Nsq': int(data['Nsq']),
        'px': float(data['px']),
        'py': float(data['py']),
        'nx': float(data['nx']),
        'ny': float(data['ny']),
        's': float(data['s']),
        'l': int(data['l']) if 'l' in data else 1,
        'R': int(data['R']),
        'total_w': float(data['total_w']),
        'pad_factor': float(data['pad_factor']),
        'win': int(data['win']) if 'win' in data else 16,
        'ax_list': data['ax_list'],
        'ay_list': data['ay_list']
    }


def resolver_ruta_modelo(nombre):
    candidatos = [
        nombre,
        os.path.join(base_dir, nombre),
        os.path.join(base_dir, "modelos", nombre),
        os.path.join(base_dir, "inferencia", nombre),
    ]
    for c in candidatos:
        if os.path.exists(c):
            return c
    return None


# -----------------------------------------------------------------------------
# Helpers internos
# -----------------------------------------------------------------------------

def _reconstruir_wrms(delta, Nx_pad, Ny_pad, A_recon, Zgrid, mask_eval, phi_in):
    """Reconstruye W_RMS dado un desplazamiento de centroides."""
    s_meas = np.concatenate([
        2.0 * np.pi * delta[:, 1] / Nx_pad,
        2.0 * np.pi * delta[:, 0] / Ny_pad
    ])
    z_coef, _, _, _ = np.linalg.lstsq(A_recon, s_meas, rcond=None)
    Wrec = np.sum(Zgrid * z_coef.reshape(1, 1, 10), axis=2)
    Wrec[~mask_eval] = np.nan
    rmse, _, _ = rms_phase_error(phi_in, Wrec, mask=mask_eval, remove_piston=True)
    return float(rmse)


def _simular_If(m, amp, p, X, Y, rho, theta, rhor_eval, thetar_eval, mask_eval):
    """Simula la pupila + propagación y devuelve If, phi_in, Nx_pad, Ny_pad."""
    phase_total, mask_total, _, _ = subaperture_grating_phase(
        X, Y, p['cx_list'], p['cy_list'], p['idx_central'],
        p['R'], p['nx'], p['ny'], p['s'], p['px'], p['py'], p['l']
    )
    Zab = amp * zernike_noll_single_mode(rho, theta, m)
    Zab[rho > 1] = 0
    phase_total[mask_total] += 2.0 * np.pi * Zab[mask_total]

    Zab_eval = amp * zernike_noll_single_mode(rhor_eval, thetar_eval, m)
    Zab_eval[~mask_eval] = 0.0
    phi_in = 2.0 * np.pi * Zab_eval
    phi_in[~mask_eval] = np.nan

    Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))
    If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, p['pad_factor'])
    return If, phi_in, Nx_pad, Ny_pad


# -----------------------------------------------------------------------------
# Evaluadores: CON y SIN PatchNet
# -----------------------------------------------------------------------------

def evaluar_con_patchnet(m, amp, p, modelos_dict, device,
                         A_recon, Zgrid, mask_eval,
                         rhor_eval, thetar_eval, X, Y, rho, theta):
    """Pipeline CON PatchNet dinámico (paridad estricta CoG vs SpotNet)."""
    If, phi_in, Nx_pad, Ny_pad = _simular_If(
        m, amp, p, X, Y, rho, theta, rhor_eval, thetar_eval, mask_eval)

    dynamic_centers, _ = pretrack_vortex_patchnet(
        If, p['ref_centroids'], device=str(device))

    cog_c = locate_weighted_centroids(
        If, p['ax_list'], p['ay_list'], Nx_pad, Ny_pad,
        p['win'], override_centers=dynamic_centers)
    res = {"CoG": _reconstruir_wrms(
        cog_c - p['ref_centroids'], Nx_pad, Ny_pad, A_recon, Zgrid, mask_eval, phi_in)}

    for m_label, net in modelos_dict.items():
        snet_c = locate_spotnet_centroids(
            If, p['ax_list'], p['ay_list'], Nx_pad, Ny_pad,
            patch_size=128, model=net, device=device,
            override_centers=dynamic_centers)
        res[m_label] = _reconstruir_wrms(
            snet_c - p['ref_centroids'], Nx_pad, Ny_pad, A_recon, Zgrid, mask_eval, phi_in)
    return res


def evaluar_sin_patchnet(m, amp, p, modelos_dict, device,
                         A_recon, Zgrid, mask_eval,
                         rhor_eval, thetar_eval, X, Y, rho, theta):
    """Pipeline SIN PatchNet — ventanas fijas sobre la referencia."""
    If, phi_in, Nx_pad, Ny_pad = _simular_If(
        m, amp, p, X, Y, rho, theta, rhor_eval, thetar_eval, mask_eval)

    cog_c = locate_weighted_centroids(
        If, p['ax_list'], p['ay_list'], Nx_pad, Ny_pad, p['win'])
    res = {"CoG": _reconstruir_wrms(
        cog_c - p['ref_centroids'], Nx_pad, Ny_pad, A_recon, Zgrid, mask_eval, phi_in)}

    for m_label, net in modelos_dict.items():
        snet_c = locate_spotnet_centroids(
            If, p['ax_list'], p['ay_list'], Nx_pad, Ny_pad,
            patch_size=128, model=net, device=device)
        res[m_label] = _reconstruir_wrms(
            snet_c - p['ref_centroids'], Nx_pad, Ny_pad, A_recon, Zgrid, mask_eval, phi_in)
    return res


# -----------------------------------------------------------------------------
# Helpers de graficación (sin línea λ/14)
# -----------------------------------------------------------------------------

def _grafico_barras(bar_labels, bar_data, modelos_cargados, titulo, out_path):
    x_idx = np.arange(len(bar_labels))
    num_series = 1 + len(modelos_cargados)
    total_width = 0.8
    width = total_width / num_series

    plt.figure(figsize=(11, 5.5))
    plt.bar(x_idx - total_width/2 + width/2, bar_data["CoG"], width,
            label='CoG Clásico', color='#2CA02C', alpha=0.85, edgecolor='black')
    for idx_s, m_label in enumerate(modelos_cargados.keys()):
        offset = x_idx - total_width/2 + width/2 + (idx_s + 1) * width
        plt.bar(offset, bar_data[m_label], width, label=m_label,
                color='#1F77B4', alpha=0.85, edgecolor='black')

    plt.title(titulo, fontsize=11.5, fontweight='bold', pad=12)
    plt.xlabel("Modos de Zernike (Noll 2 a 10)", fontsize=10.5, fontweight='bold')
    plt.ylabel(r"Error RMS de Fase $W_{\mathrm{RMS}}$ [rad]",
               fontsize=10.5, fontweight='bold')
    plt.xticks(x_idx, bar_labels, fontsize=10, fontweight='bold')
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.legend(fontsize=9.5, frameon=True, loc='upper right')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  [Guardado]: {out_path}")


def _grafico_mosaico(modelos_cargados, curves_per_mode, titulo, out_path):
    fig, axes = plt.subplots(3, 3, figsize=(15, 14))
    axes = axes.flatten()
    for idx, (spec, curves) in enumerate(zip(MODOS_EXHAUSTIVOS, curves_per_mode)):
        ax = axes[idx]
        ax.plot(spec["rango"], curves["CoG"], 'o-', color='#2CA02C',
                linewidth=2.0, markersize=5, label='CoG')
        for k in modelos_cargados.keys():
            ax.plot(spec["rango"], curves[k], 's-', color='#1F77B4',
                    linewidth=2.0, markersize=5, label=k)
        ax.set_title(f"{spec['sym']}: {spec['name']}", fontsize=10.5,
                     fontweight='bold', pad=6)
        ax.set_xlabel(r"Amplitud [$\lambda$]", fontsize=9.5, fontweight='bold')
        ax.set_ylabel(r"$W_{\mathrm{RMS}}$ [rad]", fontsize=9.5, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
        if idx == 0:
            ax.legend(fontsize=8.5, frameon=True, loc='upper left')
    plt.suptitle(titulo, fontsize=13, fontweight='bold', y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  [Guardado]: {out_path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generador Exhaustivo de Curvas de Linealidad (Z2 a Z10).")
    parser.add_argument(
        '--model', default='spotnet_model_v25.pth',
        help="Nombre del archivo del modelo SpotNet (ej. --model spotnet_model_v25.pth)"
    )
    args = parser.parse_args()

    print("=" * 82)
    print(" EVALUACIÓN EXHAUSTIVA DE LINEALIDAD Y RANGO DINÁMICO (MODOS Z2 A Z10)")
    print(" Metodología imparcial: CoG vs SpotNet — CON y SIN PatchNet")
    print("=" * 82)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo de aceleración: {device}")

    path = resolver_ruta_modelo(args.model)
    if path is None:
        print(f"Error: No se encontró el modelo '{args.model}'.")
        sys.exit(1)
    model_label = (os.path.splitext(os.path.basename(args.model))[0]
                   .replace("spotnet_model_", "SpotNet-"))
    net = SpotNet5C().to(device)
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get('model_state_dict', ckpt)
    net.load_state_dict(state)
    net.eval()
    modelos_cargados = {model_label: net}
    print(f"  [Modelo Activo]: {model_label} desde {os.path.basename(path)}")

    p = cargar_referencias()
    Rnorm = p['total_w'] / 2.0
    x = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    y = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    X, Y   = np.meshgrid(x, y)
    rho    = np.sqrt(X**2 + Y**2) / Rnorm
    theta  = np.arctan2(Y, X)

    Neval = 200
    xe, ye = np.linspace(-Rnorm, Rnorm, Neval), np.linspace(-Rnorm, Rnorm, Neval)
    Xe, Ye = np.meshgrid(xe, ye)
    rhor_eval   = np.sqrt(Xe**2 + Ye**2) / Rnorm
    thetar_eval = np.arctan2(Ye, Xe)
    mask_eval   = (rhor_eval <= 1.0)
    Zgrid   = zernike_noll_basis(rhor_eval, thetar_eval)
    A_recon = zernike_noll_derivatives_cartesian(p['cx_list'], p['cy_list'], Rnorm)

    # kwargs compartidos
    kw = dict(p=p, modelos_dict=modelos_cargados, device=device,
              A_recon=A_recon, Zgrid=Zgrid, mask_eval=mask_eval,
              rhor_eval=rhor_eval, thetar_eval=thetar_eval,
              X=X, Y=Y, rho=rho, theta=theta)

    bar_labels = [spec["sym"] for spec in MODOS_EXHAUSTIVOS]

    # =========================================================================
    # BLOQUE A: CON PatchNet
    # =========================================================================
    print("\n" + "=" * 60)
    print("[BLOQUE A — CON PatchNet] Barras (amplitudes suaves)")
    print("=" * 60)
    bar_con = {"CoG": [], **{k: [] for k in modelos_cargados}}
    for spec in MODOS_EXHAUSTIVOS:
        res = evaluar_con_patchnet(spec["mode"], spec["suave"], **kw)
        bar_con["CoG"].append(res["CoG"])
        for k in modelos_cargados:
            bar_con[k].append(res[k])
        print(f"  -> {spec['sym']:<4} ({spec['name']:<16}, {spec['suave']:.2f}λ): "
              f"CoG={res['CoG']:.4f} rad | " +
              " | ".join(f"{k}={res[k]:.4f} rad" for k in modelos_cargados))

    _grafico_barras(
        bar_labels, bar_con, modelos_cargados,
        (f"Error Residual de Reconstrucción de Fase (Z2–Z10, Régimen Limpio, CON PatchNet)\n"
         f"Evaluación Exhaustiva — CoG vs {model_label} con Pre-tracking PatchNet"),
        os.path.join(base_dir, f"grafico_barras_linealidad_con_patchnet_{model_label}.png")
    )

    print("\n[BLOQUE A — CON PatchNet] Mosaico de curvas de barrido...")
    curves_con = []
    for spec in MODOS_EXHAUSTIVOS:
        print(f"  -> {spec['sym']}: {spec['name']} ({len(spec['rango'])} puntos)...")
        c = {"CoG": [], **{k: [] for k in modelos_cargados}}
        for a in spec["rango"]:
            res = evaluar_con_patchnet(spec["mode"], a, **kw)
            c["CoG"].append(res["CoG"])
            for k in modelos_cargados:
                c[k].append(res[k])
        curves_con.append(c)

    _grafico_mosaico(
        modelos_cargados, curves_con,
        (f"Curvas de Linealidad y Rango Dinámico (Z2–Z10, Régimen Limpio, CON PatchNet)\n"
         f"Comparativa Imparcial: CoG vs {model_label} sobre Pre-tracking Dinámico PatchNet"),
        os.path.join(base_dir, f"grafico_mosaico_linealidad_con_patchnet_{model_label}.png")
    )

    # =========================================================================
    # BLOQUE B: SIN PatchNet (ventanas fijas sobre referencia)
    # =========================================================================
    print("\n" + "=" * 60)
    print("[BLOQUE B — SIN PatchNet] Barras (amplitudes suaves)")
    print("=" * 60)
    bar_sin = {"CoG": [], **{k: [] for k in modelos_cargados}}
    for spec in MODOS_EXHAUSTIVOS:
        res = evaluar_sin_patchnet(spec["mode"], spec["suave"], **kw)
        bar_sin["CoG"].append(res["CoG"])
        for k in modelos_cargados:
            bar_sin[k].append(res[k])
        print(f"  -> {spec['sym']:<4} ({spec['name']:<16}, {spec['suave']:.2f}λ): "
              f"CoG={res['CoG']:.4f} rad | " +
              " | ".join(f"{k}={res[k]:.4f} rad" for k in modelos_cargados))

    _grafico_barras(
        bar_labels, bar_sin, modelos_cargados,
        (f"Error Residual de Reconstrucción de Fase (Z2–Z10, Régimen Limpio, SIN PatchNet)\n"
         f"Evaluación Exhaustiva — CoG vs {model_label} en Ventanas Fijas"),
        os.path.join(base_dir, f"grafico_barras_linealidad_sin_patchnet_{model_label}.png")
    )

    print("\n[BLOQUE B — SIN PatchNet] Mosaico de curvas de barrido...")
    curves_sin = []
    for spec in MODOS_EXHAUSTIVOS:
        print(f"  -> {spec['sym']}: {spec['name']} ({len(spec['rango'])} puntos)...")
        c = {"CoG": [], **{k: [] for k in modelos_cargados}}
        for a in spec["rango"]:
            res = evaluar_sin_patchnet(spec["mode"], a, **kw)
            c["CoG"].append(res["CoG"])
            for k in modelos_cargados:
                c[k].append(res[k])
        curves_sin.append(c)

    _grafico_mosaico(
        modelos_cargados, curves_sin,
        (f"Curvas de Linealidad y Rango Dinámico (Z2–Z10, Régimen Limpio, SIN PatchNet)\n"
         f"Comparativa Imparcial: CoG vs {model_label} con Ventanas Fijas"),
        os.path.join(base_dir, f"grafico_mosaico_linealidad_sin_patchnet_{model_label}.png")
    )

    print("\n" + "=" * 82)
    print(" EVALUACIÓN COMPLETADA — 4 GRÁFICOS GENERADOS (CON y SIN PatchNet)")
    print("=" * 82)


if __name__ == '__main__':
    main()
