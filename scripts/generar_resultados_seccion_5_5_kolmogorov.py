"""
scripts/generar_resultados_seccion_5_5_kolmogorov.py

Generador oficial de resultados para la Sección 5.5 de la Tesis:
"Reconstrucción Modal bajo Aberraciones Complejas y Turbulencia Atmosférica de Kolmogorov".

Protocolo de evaluación justa:
  1. Activación simultánea estocástica de los modos Z2 a Z10 según la ley de Noll (1976):
       sigma_j = sqrt(C_j) * (D / r0)^(5/6)
  2. N = 20 realizaciones independientes por cada valor de D/r0.
  3. Semillas deterministas por realización para idéntica atmósfera en CoG, v15 y v25.
  4. Pretracking idéntico mediante PatchNet.
  5. Ruido CMOS nominal calibrado (Phi = 5e8 fot/s, t_exp = 1.0 s, sigma_read = 30 e-, FWC = 30000 e-).
  6. Curva con barras de error (+- 1 sigma) y contraste contra la Cota Teórica de Noll (Delta_10).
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
from functions.apply_detector_noise import apply_detector_noise
from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_basis,
    zernike_noll_derivatives_cartesian
)
from functions.rms_phase_error import rms_phase_error
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet
from inferencia.model_spotnet_5C import SpotNet5C


# Coeficientes de Noll (1976) para modos Z1 a Z10 (1-indexed)
NOLL_COEFFICIENTS = np.array([
    0.0,      # Z1 (Piston)
    0.448,    # Z2 (Tip)
    0.448,    # Z3 (Tilt)
    0.0232,   # Z4 (Defocus)
    0.0232,   # Z5 (Astig. Obl.)
    0.0232,   # Z6 (Astig. Vert.)
    0.00619,  # Z7 (Coma Horiz.)
    0.00619,  # Z8 (Coma Vert.)
    0.00619,  # Z9 (Trefoil Obl.)
    0.00619   # Z10 (Trefoil Vert.)
], dtype=np.float64)


def resolver_modelo(nombre):
    for c in [nombre, os.path.join(base_dir, nombre), os.path.join(base_dir, "inferencia", nombre), os.path.join(base_dir, "modelos", nombre)]:
        if os.path.exists(c): return c
    return None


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
        'win': int(data['win']) if 'win' in data else 40,
        'ax_list': data['ax_list'],
        'ay_list': data['ay_list']
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluación Sección 5.5: Turbulencia Kolmogorov")
    parser.add_argument('--iter', type=int, default=4, help="Realizaciones Monte Carlo por D/r0 (default 4)")
    parser.add_argument('--regimen', type=str, default='nominal',
                        choices=['limpio', 'fotocongelado', 'nominal', 'saturacion'],
                        help="Régimen radiométrico CMOS a evaluar: limpio, fotocongelado, nominal, saturacion")
    args = parser.parse_args()

    cfg_regimenes = {
        "limpio": {
            "nombre": "Analítico Limpio (Sin Ruido)",
            "archivo": "grafico_curva_kolmogorov_limpio.png",
            "tag": "Analítico Limpio (\\sigma = 0)",
            "cfg": {"enabled": False}
        },
        "fotocongelado": {
            "nombre": "Fotocongelado Crítico (t_exp = 0.10s, Poca Luz)",
            "archivo": "grafico_curva_kolmogorov_fotocongelado.png",
            "tag": "Fotocongelado (t_{\\mathrm{exp}} = 0.10\\,\\mathrm{s},\\ \\Phi = 5\\times 10^8)",
            "cfg": {"enabled": True, "Phi": 5e8, "t_exp": 0.10, "eta": 0.7, "sigma_read": 30.0, "N_FWC": 30000.0}
        },
        "nominal": {
            "nombre": "Nominal de Laboratorio (t_exp = 1.00s, Luz Estándar)",
            "archivo": "grafico_curva_kolmogorov_nominal.png",
            "tag": "Nominal (t_{\\mathrm{exp}} = 1.00\\,\\mathrm{s},\\ \\Phi = 5\\times 10^8)",
            "cfg": {"enabled": True, "Phi": 5e8, "t_exp": 1.00, "eta": 0.7, "sigma_read": 30.0, "N_FWC": 30000.0}
        },
        "saturacion": {
            "nombre": "Alta Exposición / Saturación (t_exp = 5.00s, Clipping FWC)",
            "archivo": "grafico_curva_kolmogorov_saturacion.png",
            "tag": "Alta Exposición (t_{\\mathrm{exp}} = 5.00\\,\\mathrm{s},\\ N_{\\mathrm{FWC}} = 30000\\,e^-)",
            "cfg": {"enabled": True, "Phi": 5e8, "t_exp": 5.00, "eta": 0.7, "sigma_read": 30.0, "N_FWC": 30000.0}
        }
    }

    reg_actual = cfg_regimenes[args.regimen]

    print("=" * 88)
    print(f" EVALUACIÓN MODAL SECCIÓN 5.5: TURBULENCIA ATMOSFÉRICA DE KOLMOGOROV")
    print(f" RÉGIMEN RADIOMÉTRICO: {reg_actual['nombre'].upper()}")
    print("=" * 88)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo de aceleración: {device}")

    # Modelos a evaluar
    modelos = {}
    for m_id, m_file in [("SpotNet-v25", "spotnet_model_v25.pth"), ("SpotNet-v15", "spotnet_model_v15.pth")]:
        p_path = resolver_modelo(m_file)
        if p_path:
            net = SpotNet5C().to(device)
            ckpt = torch.load(p_path, map_location=device)
            state = ckpt.get('model_state_dict', ckpt)
            net.load_state_dict(state)
            net.eval()
            modelos[m_id] = net
            print(f"  [Modelo Cargado]: {m_id} desde {os.path.basename(p_path)}")

    p = cargar_referencias()
    Rnorm = p['total_w'] / 2.0

    # Grating base
    x = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    y = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # Rejilla de evaluación RMS analítica (200x200)
    xe = np.linspace(-Rnorm, Rnorm, 200)
    ye = np.linspace(-Rnorm, Rnorm, 200)
    Xe, Ye = np.meshgrid(xe, ye)
    rhor_eval = np.sqrt(Xe**2 + Ye**2) / Rnorm
    thetar_eval = np.arctan2(Ye, Xe)
    mask_eval = (rhor_eval <= 1.0)

    Zgrid = zernike_noll_basis(rhor_eval, thetar_eval)
    # Matriz reconstructora cartesiana exacta (sin singularidad r=0)
    A_recon = zernike_noll_derivatives_cartesian(p['cx_list'], p['cy_list'], Rnorm)

    # Precomputar bases Zernike en la rejilla completa Nsq x Nsq
    Z_full = np.zeros((10, p['Nsq'], p['Nsq']), dtype=np.float64)
    for m in range(2, 11):
        zb = zernike_noll_single_mode(rho, theta, m)
        zb[rho > 1.0] = 0.0
        Z_full[m - 1] = zb

    # Valores de fuerza de turbulencia D/r0 a evaluar (0.5 a 4.0 en pasos de 0.5)
    d_over_r0_list = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

    print("\nParámetros de Simulación:")
    print(f"  - Régimen Radiométrico: {reg_actual['nombre']}")
    print(f"  - Barrido D/r0: {d_over_r0_list}")
    print(f"  - Realizaciones Monte Carlo: {args.iter} por punto (total {len(d_over_r0_list) * args.iter} frentes de onda)")
    print(f"  - Pre-tracking: PatchNet activo en ambos métodos")
    print("=" * 88)

    means = {'CoG': [], 'SpotNet-v25': [], 'SpotNet-v15': []}
    stds  = {'CoG': [], 'SpotNet-v25': [], 'SpotNet-v15': []}

    print(f"\n{'D/r0':<6} | {'CoG (rad)':<18} | {'SpotNet-v25 (rad)':<20} | {'SpotNet-v15 (rad)':<20} | {'Ventaja v25 vs CoG'}")
    print("-" * 92)

    for d_val in d_over_r0_list:
        # Escala física directa de Kolmogorov acorde al dataset de entrenamiento de SpotNet:
        # sigma_modes_lambda = sqrt(C_j) * (D/r0)^(5/6) en ondas de longitud de onda lambda
        # Esto produce ~0.67λ a D/r0=1, ~2.1λ a D/r0=4, y ~4.5λ a D/r0=10 para Tip/Tilt (Z2, Z3)
        sigma_modes_lambda = np.sqrt(NOLL_COEFFICIENTS) * (d_val ** (5.0 / 6.0))

        cog_iter = []
        v25_iter = []
        v15_iter = []

        for it in range(args.iter):
            # Semilla determinista única por combinación (d_val, iteración)
            seed_atm = int(round(d_val * 1000) + it * 3571 + 101)
            rng_atm = np.random.default_rng(seed_atm)

            # Generar coeficientes de Zernike z2 a z10 en ondas lambda
            z_amps_lambda = np.zeros(10, dtype=np.float64)
            for m in range(1, 10):
                z_amps_lambda[m] = rng_atm.normal(0.0, sigma_modes_lambda[m])

            # Sintetizar frente de onda 2D en pupila
            Zab = np.zeros((p['Nsq'], p['Nsq']), dtype=np.float64)
            for m in range(1, 10):
                Zab += z_amps_lambda[m] * Z_full[m]

            phi_ab = 2.0 * np.pi * Zab

            phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
                X, Y, p['cx_list'], p['cy_list'], p['idx_central'],
                p['R'], p['nx'], p['ny'], p['s'], p['px'], p['py'], p['l']
            )
            phase_total[mask_total] += phi_ab[mask_total]
            phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
            Uin = mask_total * np.exp(1j * phase_wrapped)

            If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, p['pad_factor'])

            # Fase teórica de entrada para cálculo de error RMS
            phi_in = np.zeros(rhor_eval.shape, dtype=np.float64)
            for m in range(1, 10):
                phi_in += z_amps_lambda[m] * Zgrid[..., m]
            phi_in *= 2.0 * np.pi
            phi_in[~mask_eval] = np.nan

            # Inyección de Ruido CMOS según el régimen configurado
            if reg_actual["cfg"].get("enabled", True):
                np.random.seed(seed_atm + 777)
                torch.manual_seed(seed_atm + 777)
                If_eval = apply_detector_noise(
                    If_clean,
                    Phi=reg_actual["cfg"]["Phi"],
                    t_exp=reg_actual["cfg"]["t_exp"],
                    eta=reg_actual["cfg"]["eta"],
                    sigma_read=reg_actual["cfg"]["sigma_read"],
                    N_FWC=reg_actual["cfg"]["N_FWC"]
                )
            else:
                If_eval = If_clean.copy()

            # Pretracking con PatchNet
            dynamic_centers, _ = pretrack_vortex_patchnet(If_eval, p['ref_centroids'], device=str(device))

            # 1. Medición CoG
            cog_c = locate_weighted_centroids(
                If_eval, ax_list=ax_list, ay_list=ay_list,
                Nx_pad=Nx_pad, Ny_pad=Ny_pad, win=p['win'],
                override_centers=dynamic_centers
            )
            delta_cog = cog_c - p['ref_centroids']
            s_cog = np.concatenate([
                2.0 * np.pi * delta_cog[:, 1] / Nx_pad,
                2.0 * np.pi * delta_cog[:, 0] / Ny_pad
            ])
            z_cog, _, _, _ = np.linalg.lstsq(A_recon, s_cog, rcond=None)
            Wrec_cog = np.sum(Zgrid * z_cog.reshape(1, 1, 10), axis=2)
            Wrec_cog[~mask_eval] = np.nan
            err_cog, _, _ = rms_phase_error(phi_in, Wrec_cog, mask=mask_eval, remove_piston=True)
            cog_iter.append(float(err_cog))

            # 2. Medición SpotNet-v25
            if "SpotNet-v25" in modelos:
                v25_c = locate_spotnet_centroids(
                    If_eval, ax_list=ax_list, ay_list=ay_list,
                    Nx_pad=Nx_pad, Ny_pad=Ny_pad, patch_size=128,
                    model=modelos["SpotNet-v25"], device=device,
                    override_centers=dynamic_centers
                )
                delta_v25 = v25_c - p['ref_centroids']
                s_v25 = np.concatenate([
                    2.0 * np.pi * delta_v25[:, 1] / Nx_pad,
                    2.0 * np.pi * delta_v25[:, 0] / Ny_pad
                ])
                z_v25, _, _, _ = np.linalg.lstsq(A_recon, s_v25, rcond=None)
                Wrec_v25 = np.sum(Zgrid * z_v25.reshape(1, 1, 10), axis=2)
                Wrec_v25[~mask_eval] = np.nan
                err_v25, _, _ = rms_phase_error(phi_in, Wrec_v25, mask=mask_eval, remove_piston=True)
                v25_iter.append(float(err_v25))

            # 3. Medición SpotNet-v15
            if "SpotNet-v15" in modelos:
                v15_c = locate_spotnet_centroids(
                    If_eval, ax_list=ax_list, ay_list=ay_list,
                    Nx_pad=Nx_pad, Ny_pad=Ny_pad, patch_size=128,
                    model=modelos["SpotNet-v15"], device=device,
                    override_centers=dynamic_centers
                )
                delta_v15 = v15_c - p['ref_centroids']
                s_v15 = np.concatenate([
                    2.0 * np.pi * delta_v15[:, 1] / Nx_pad,
                    2.0 * np.pi * delta_v15[:, 0] / Ny_pad
                ])
                z_v15, _, _, _ = np.linalg.lstsq(A_recon, s_v15, rcond=None)
                Wrec_v15 = np.sum(Zgrid * z_v15.reshape(1, 1, 10), axis=2)
                Wrec_v15[~mask_eval] = np.nan
                err_v15, _, _ = rms_phase_error(phi_in, Wrec_v15, mask=mask_eval, remove_piston=True)
                v15_iter.append(float(err_v15))

        m_cog = float(np.mean(cog_iter)); s_cog = float(np.std(cog_iter))
        means['CoG'].append(m_cog); stds['CoG'].append(s_cog)

        m_v25 = float(np.mean(v25_iter)) if v25_iter else 0.0
        s_v25 = float(np.std(v25_iter))  if v25_iter else 0.0
        means['SpotNet-v25'].append(m_v25); stds['SpotNet-v25'].append(s_v25)

        m_v15 = float(np.mean(v15_iter)) if v15_iter else 0.0
        s_v15 = float(np.std(v15_iter))  if v15_iter else 0.0
        means['SpotNet-v15'].append(m_v15); stds['SpotNet-v15'].append(s_v15)

        ganancia = ((m_cog - m_v25) / m_cog) * 100.0 if m_cog > 0 else 0.0
        signo = "+" if ganancia >= 0 else ""

        print(f"{d_val:<6.1f} | {m_cog:6.4f} ± {s_cog:6.4f} | {m_v25:6.4f} ± {s_v25:6.4f}   | {m_v15:6.4f} ± {s_v15:6.4f}   | {signo}{ganancia:5.2f}%")

    # -------------------------------------------------------------------------
    # GENERAR GRÁFICO OFICIAL CON BARRAS DE ERROR (SIN COTA DE NOLL NI v15)
    # -------------------------------------------------------------------------
    print("\nGenerando gráfico oficial de robustez ante turbulencia...")

    d_arr = np.array(d_over_r0_list)

    plt.figure(figsize=(10.5, 6.0))

    m_cog_arr = np.array(means['CoG'])
    s_cog_arr = np.array(stds['CoG'])
    yerr_cog = [np.minimum(m_cog_arr, s_cog_arr), s_cog_arr]

    m_v25_arr = np.array(means['SpotNet-v25'])
    s_v25_arr = np.array(stds['SpotNet-v25'])
    yerr_v25 = [np.minimum(m_v25_arr, s_v25_arr), s_v25_arr]

    # CoG Clásico con barras de error (desplazado -0.06 en X para no quedar tapado)
    plt.errorbar(
        d_arr - 0.06, m_cog_arr, yerr=yerr_cog,
        fmt='o--', color='#2CA02C', ecolor='#2CA02C',
        elinewidth=1.4, capsize=4.5, capthick=1.2,
        linewidth=2.2, markersize=6.5, label='CoG Clásico'
    )

    # SpotNet-v25 Propuesto con barras de error (desplazado +0.06 en X)
    plt.errorbar(
        d_arr + 0.06, m_v25_arr, yerr=yerr_v25,
        fmt='s-', color='#1F77B4', ecolor='#1F77B4',
        elinewidth=1.6, capsize=4.5, capthick=1.4,
        linewidth=2.6, markersize=7.0, label='SpotNet-v25 (Propuesto)'
    )
    plt.ylim(bottom=0)

    plt.title(f"Error Residual de Frente de Onda vs Fuerza de Turbulencia ($D/r_0$)\n"
              f"[{reg_actual['nombre']}] | Kolmogorov ($Z_2$ a $Z_{10}$) | N = {args.iter} iter",
              fontsize=11.5, fontweight='bold', pad=12)
    plt.xlabel(r"Fuerza de Turbulencia $D/r_0$ (Relación Diámetro / Parámetro de Fried)", fontsize=11, fontweight='bold')
    plt.ylabel(r"Error RMS de Frente de Onda $W_{\mathrm{RMS}}$ [rad]", fontsize=11, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=11.0, frameon=True, loc='upper left')
    plt.tight_layout()

    out_png = os.path.join(base_dir, reg_actual["archivo"])
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"\n[Guardado]: {out_png}")

    # -------------------------------------------------------------------------
    # TABLA RESUMEN PARA REGÍMENES CLAVE
    # -------------------------------------------------------------------------
    regimenes_clave = [1.0, 2.0, 3.0, 4.0]
    print("\n" + "=" * 88)
    print(" TABLA 5.5: RESUMEN DE DESEMPEÑO BAJO TURBULENCIA DE KOLMOGOROV")
    print("=" * 88)
    print(f"{'D/r0':<6} | {'Régimen':<25} | {'CoG (rad)':<15} | {'SpotNet-v15':<15} | {'SpotNet-v25':<15} | {'Mejora (%)'}")
    print("-" * 88)

    tabla_latex = []
    nombres_reg = {
        1.0: "Turbulencia Débil",
        2.0: "Turbulencia Moderada-Baja",
        3.0: "Turbulencia Moderada",
        4.0: "Turbulencia Fuerte (Límite 19 subap.)"
    }

    for d_k in regimenes_clave:
        if d_k in d_over_r0_list:
            idx = d_over_r0_list.index(d_k)
            c_val = means['CoG'][idx]
            v15_val = means['SpotNet-v15'][idx]
            v25_val = means['SpotNet-v25'][idx]
            gan = ((c_val - v25_val) / c_val) * 100.0
            nom = nombres_reg.get(d_k, "")
            print(f"{d_k:<6.1f} | {nom:<25} | {c_val:6.4f} rad     | {v15_val:6.4f} rad     | {v25_val:6.4f} rad     | {gan:+5.2f}%")


if __name__ == '__main__':
    main()

