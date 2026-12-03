"""
scripts/generar_resultados_seccion_5_4_ruido_cmos.py

Generador oficial de resultados para la Sección 5.4 de la Tesis:
"Resistencia a la Degradación Radiométrica y Ruido CMOS".

Ejecuta:
  1. Gráfico de barras modal (Z2 a Z10) bajo Ruido CMOS Nominal de Laboratorio.
  2. Curva de degradación frente al tiempo de exposición t_exp (Barrido de SNR/Flujo).
  3. Cálculo de la Tabla cuantitativa de RMSE_spot (en píxeles) para los regímenes radiométricos.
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
from functions.apply_detector_noise import apply_detector_noise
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


MODOS_EXHAUSTIVOS = [
    {"mode": 2,  "sym": "Z2",  "name": "Tip X",          "amp": 1.0},
    {"mode": 3,  "sym": "Z3",  "name": "Tilt Y",         "amp": 1.0},
    {"mode": 4,  "sym": "Z4",  "name": "Defocus",        "amp": 0.8},
    {"mode": 5,  "sym": "Z5",  "name": "Astig. Obl.",    "amp": 0.8},
    {"mode": 6,  "sym": "Z6",  "name": "Astig. Vert.",   "amp": 0.8},
    {"mode": 7,  "sym": "Z7",  "name": "Coma Horiz.",    "amp": 0.4},
    {"mode": 8,  "sym": "Z8",  "name": "Coma Vert.",     "amp": 0.4},
    {"mode": 9,  "sym": "Z9",  "name": "Trefoil Obl.",   "amp": 0.4},
    {"mode": 10, "sym": "Z10", "name": "Trefoil Vert.",  "amp": 0.4},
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
        'win': int(data['win']) if 'win' in data else 40,
        'ax_list': data['ax_list'],
        'ay_list': data['ay_list']
    }


def resolver_modelo(nombre):
    for c in [nombre, os.path.join(base_dir, nombre), os.path.join(base_dir, "inferencia", nombre), os.path.join(base_dir, "modelos", nombre)]:
        if os.path.exists(c): return c
    return None


def simular_campo_fourier(modes, amps, p, X, Y, rho, theta, rhor_eval, thetar_eval, mask_eval, noise_cfg=None):
    """Genera el plano de Fourier con aberración e inyección opcional de ruido CMOS."""
    phase_total, mask_total, _, _ = subaperture_grating_phase(
        X, Y, p['cx_list'], p['cy_list'], p['idx_central'],
        p['R'], p['nx'], p['ny'], p['s'], p['px'], p['py'], p['l']
    )
    Zab = np.zeros_like(rho)
    Zab_eval = np.zeros_like(rhor_eval)
    for m, a in zip(modes, amps):
        Zab += a * zernike_noll_single_mode(rho, theta, m)
        Zab_eval += a * zernike_noll_single_mode(rhor_eval, thetar_eval, m)
    Zab[rho > 1] = 0
    phase_total[mask_total] += 2.0 * np.pi * Zab[mask_total]

    Zab_eval[~mask_eval] = 0.0
    phi_in = 2.0 * np.pi * Zab_eval
    phi_in[~mask_eval] = np.nan

    Uin = mask_total * np.exp(1j * np.mod(phase_total, 2.0 * np.pi))
    If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, p['pad_factor'])

    # Aplicar ruido CMOS si está configurado
    if noise_cfg and noise_cfg.get("enabled", False):
        If = apply_detector_noise(
            If,
            Phi=noise_cfg.get("Phi", 5e8),
            t_exp=noise_cfg.get("t_exp", 1.0),
            eta=noise_cfg.get("eta", 0.7),
            sigma_read=noise_cfg.get("sigma_read", 30.0),
            N_FWC=noise_cfg.get("N_FWC", 30000.0)
        )

    return If, phi_in, Nx_pad, Ny_pad


def evaluar_caso(modes, amps, noise_cfg, p, models_dict, device, A_recon, Zgrid, mask_eval, rhor_eval, thetar_eval, X, Y, rho, theta):
    """Evalúa un caso calculando tanto W_RMS [rad] como RMSE_spot [px]."""
    If, phi_in, Nx_pad, Ny_pad = simular_campo_fourier(
        modes, amps, p, X, Y, rho, theta, rhor_eval, thetar_eval, mask_eval, noise_cfg
    )

    # 1. Pre-tracking PatchNet
    dyn_centers, _ = pretrack_vortex_patchnet(If, p['ref_centroids'], device=str(device))

    # 2. Ground truth de posición exacta por subapertura
    z_vec = np.zeros(10)
    for m, a in zip(modes, amps):
        z_vec[m - 1] = 2.0 * np.pi * a
    grad_W = A_recon @ z_vec
    gt_dy = (grad_W[19:] * Ny_pad) / (2.0 * np.pi)
    gt_dx = (grad_W[:19] * Nx_pad) / (2.0 * np.pi)
    gt_pos = p['ref_centroids'] + np.column_stack([gt_dy, gt_dx])

    res = {}

    # CoG
    cog_c = locate_weighted_centroids(
        If, p['ax_list'], p['ay_list'], Nx_pad, Ny_pad, p['win'], override_centers=dyn_centers
    )
    delta_cog = cog_c - p['ref_centroids']
    s_meas_cog = np.concatenate([
        2.0 * np.pi * delta_cog[:, 1] / Nx_pad,
        2.0 * np.pi * delta_cog[:, 0] / Ny_pad
    ])
    z_cog, _, _, _ = np.linalg.lstsq(A_recon, s_meas_cog, rcond=None)
    Wrec_cog = np.sum(Zgrid * z_cog.reshape(1, 1, 10), axis=2)
    Wrec_cog[~mask_eval] = np.nan
    rmse_phase_cog, _, _ = rms_phase_error(phi_in, Wrec_cog, mask=mask_eval, remove_piston=True)
    rmse_spot_cog = np.sqrt(np.mean(np.sum((cog_c - gt_pos)**2, axis=1)))
    res["CoG"] = {"w_rms": float(rmse_phase_cog), "spot_px": float(rmse_spot_cog)}

    # Modelos SpotNet
    for m_label, net in models_dict.items():
        snet_c = locate_spotnet_centroids(
            If, p['ax_list'], p['ay_list'], Nx_pad, Ny_pad,
            patch_size=128, model=net, device=device, override_centers=dyn_centers
        )
        delta_snet = snet_c - p['ref_centroids']
        s_meas_snet = np.concatenate([
            2.0 * np.pi * delta_snet[:, 1] / Nx_pad,
            2.0 * np.pi * delta_snet[:, 0] / Ny_pad
        ])
        z_snet, _, _, _ = np.linalg.lstsq(A_recon, s_meas_snet, rcond=None)
        Wrec_snet = np.sum(Zgrid * z_snet.reshape(1, 1, 10), axis=2)
        Wrec_snet[~mask_eval] = np.nan
        rmse_phase_snet, _, _ = rms_phase_error(phi_in, Wrec_snet, mask=mask_eval, remove_piston=True)
        rmse_spot_snet = np.sqrt(np.mean(np.sum((snet_c - gt_pos)**2, axis=1)))
        res[m_label] = {"w_rms": float(rmse_phase_snet), "spot_px": float(rmse_spot_snet)}

    return res


def main():
    print("=" * 86)
    print(" EVALUACIÓN RADIOMÉTRICA SECCIÓN 5.4: RUIDO CMOS, EXPOSICIÓN Y SATURACIÓN")
    print("=" * 86)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo de aceleración: {device}")

    # Cargar SpotNet-v25 y SpotNet-v15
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
    x = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    y = np.arange(-p['Nsq'] / 2, p['Nsq'] / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    Neval = 200
    xe = np.linspace(-Rnorm, Rnorm, Neval)
    ye = np.linspace(-Rnorm, Rnorm, Neval)
    Xe, Ye = np.meshgrid(xe, ye)
    rhor_eval = np.sqrt(Xe**2 + Ye**2) / Rnorm
    thetar_eval = np.arctan2(Ye, Xe)
    mask_eval = (rhor_eval <= 1.0)
    Zgrid = zernike_noll_basis(rhor_eval, thetar_eval)
    A_recon = zernike_noll_derivatives_cartesian(p['cx_list'], p['cy_list'], Rnorm)

    kw = dict(p=p, models_dict=modelos, device=device, A_recon=A_recon, Zgrid=Zgrid,
              mask_eval=mask_eval, rhor_eval=rhor_eval, thetar_eval=thetar_eval,
              X=X, Y=Y, rho=rho, theta=theta)

    # -------------------------------------------------------------------------
    # PARTE 1: Gráficos de Barras Modales (Z2 a Z10) para 5 Tiempos de Exposición
    # -------------------------------------------------------------------------
    casos_barras = [
        {
            "tag": "0.10s",
            "t_exp": 0.10,
            "label_texp": "0.10 s (Exposición Corta)",
            "archivo": "grafico_barras_modos_puros_ruido_texp_0.10s.png"
        },
        {
            "tag": "0.50s",
            "t_exp": 0.50,
            "label_texp": "0.50 s (Exposición Media Baja)",
            "archivo": "grafico_barras_modos_puros_ruido_texp_0.50s.png"
        },
        {
            "tag": "1.00s",
            "t_exp": 1.00,
            "label_texp": "1.00 s (Nominal de Laboratorio)",
            "archivo": "grafico_barras_modos_puros_ruido_texp_1.00s.png"
        },
        {
            "tag": "3.50s",
            "t_exp": 3.50,
            "label_texp": "3.50 s (Alta Exposición / Cuasi-Saturación)",
            "archivo": "grafico_barras_modos_puros_ruido_texp_3.50s.png"
        },
        {
            "tag": "5.00s",
            "t_exp": 5.00,
            "label_texp": "5.00 s (Exposición Máxima / Saturación FWC)",
            "archivo": "grafico_barras_modos_puros_ruido_texp_5.00s.png"
        }
    ]

    bar_labels = [m["sym"] for m in MODOS_EXHAUSTIVOS]
    x_idx = np.arange(len(bar_labels))
    width = 0.38

    for cb in casos_barras:
        print("\n" + "=" * 60)
        print(f"[PARTE 1] Barras Modales (Z2 a Z10) — {cb['label_texp']}")
        print("=" * 60)
        noise_cfg = {"enabled": True, "Phi": 5e8, "t_exp": cb["t_exp"], "sigma_read": 30.0}

        bar_cog = []
        bar_v25 = []

        for spec in MODOS_EXHAUSTIVOS:
            res = evaluar_caso([spec["mode"]], [spec["amp"]], noise_cfg, **kw)
            bar_cog.append(res["CoG"]["w_rms"])
            bar_v25.append(res["SpotNet-v25"]["w_rms"])
            print(f"  -> {spec['sym']:<4} ({spec['name']:<18}, {spec['amp']:.2f}λ): "
                  f"CoG = {res['CoG']['w_rms']:.4f} rad | SpotNet-v25 = {res['SpotNet-v25']['w_rms']:.4f} rad")

        # Graficar y guardar cada barra
        plt.figure(figsize=(11, 5.5))
        plt.bar(x_idx - width/2, bar_cog, width, label='CoG Clásico', color='#2CA02C', alpha=0.85, edgecolor='black')
        plt.bar(x_idx + width/2, bar_v25, width, label='SpotNet-v25 (Propuesto)', color='#1F77B4', alpha=0.85, edgecolor='black')
        plt.title(f"Error Residual de Frente de Onda bajo Ruido CMOS — $t_{{\\mathrm{{exp}}}} = {cb['t_exp']:.2f}\\,\\mathrm{{s}}$\n"
                  f"({cb['label_texp']} | $\\Phi = 5\\times 10^8\\,\\mathrm{{fot/s}},\\ \\sigma_{{\\mathrm{{read}}}} = 30\\,e^-$)",
                  fontsize=11.5, fontweight='bold', pad=12)
        plt.xlabel("Modos de Zernike (Noll 2 a 10)", fontsize=10.5, fontweight='bold')
        plt.ylabel(r"Error RMS de Fase $W_{\mathrm{RMS}}$ [rad]", fontsize=10.5, fontweight='bold')
        plt.xticks(x_idx, bar_labels, fontsize=10, fontweight='bold')
        plt.grid(axis='y', linestyle=':', alpha=0.6)
        plt.legend(fontsize=10, frameon=True)
        plt.tight_layout()
        out_barras = os.path.join(base_dir, cb["archivo"])
        plt.savefig(out_barras, dpi=300)
        plt.close()
        print(f"  [Guardado]: {out_barras}")

    # -------------------------------------------------------------------------
    # PARTE 2: Curva de Degradación Radiométrica (3 Mezclas Representativas)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("[PARTE 2] Barrido Radiométrico: Curvas de Robustez vs t_exp (3 Mezclas)")
    print("=" * 60)

    mezclas = [
        {
            "tag": "Mezcla A — Aberración Suave",
            "desc": r"$Z_4{=}0.5\lambda,\ Z_5{=}0.4\lambda$ (Solo 2.º Orden)",
            "modes": [4, 5],
            "amps":  [0.5, 0.4],
            "color_cog": "#74C476",
            "color_v25": "#6BAED6"
        },
        {
            "tag": "Mezcla B — Aberración Media",
            "desc": r"$Z_4{=}0.8\lambda,\ Z_6{=}0.6\lambda,\ Z_8{=}0.4\lambda$ (Órdenes Mixtos)",
            "modes": [4, 6, 8],
            "amps":  [0.8, 0.6, 0.4],
            "color_cog": "#238B45",
            "color_v25": "#2171B5"
        },
        {
            "tag": "Mezcla C — Aberración Severa",
            "desc": r"$Z_7{=}Z_8{=}Z_9{=}Z_{10}{=}0.4\lambda$ (Coma y Trefoil Puros)",
            "modes": [7, 8, 9, 10],
            "amps":  [0.4, 0.4, 0.4, 0.4],
            "color_cog": "#00441B",
            "color_v25": "#08306B"
        }
    ]

    t_exp_list = [0.05, 0.08, 0.12, 0.20, 0.35, 0.60, 1.00, 1.80, 3.00, 5.00]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)

    for ax, mez in zip(axes, mezclas):
        print(f"\n--- Evaluando {mez['tag']} ---")
        c_cog = []
        c_v25 = []
        for t_val in t_exp_list:
            cfg = {"enabled": True, "Phi": 5e8, "t_exp": t_val, "sigma_read": 30.0}
            res = evaluar_caso(mez["modes"], mez["amps"], cfg, **kw)
            c_cog.append(res["CoG"]["w_rms"])
            c_v25.append(res["SpotNet-v25"]["w_rms"])
            print(f"  [{mez['tag']}] t_exp={t_val:5.3f}s: CoG={res['CoG']['w_rms']:6.4f} rad | SpotNet-v25={res['SpotNet-v25']['w_rms']:6.4f} rad")

        ax.plot(t_exp_list, c_cog, 'o--', color=mez['color_cog'], lw=2.2, markersize=5, label='CoG Clásico')
        ax.plot(t_exp_list, c_v25, 's-', color=mez['color_v25'], lw=2.4, markersize=5, label='SpotNet-v25')
        ax.set_xscale('log')
        ax.set_title(mez["tag"] + "\n" + mez["desc"], fontsize=9.5, fontweight='bold', pad=8)
        ax.set_xlabel(r"Tiempo de Exposición $t_{\mathrm{exp}}$ [s]", fontsize=10, fontweight='bold')
        ax.grid(True, which="both", ls=":", alpha=0.6)
        ax.legend(fontsize=9.5, frameon=True)

    axes[0].set_ylabel(r"Error RMS de Frente de Onda $W_{\mathrm{RMS}}$ [rad]", fontsize=10.5, fontweight='bold')
    plt.tight_layout()
    out_curva = os.path.join(base_dir, "grafico_curva_degradacion_ruido_snr.png")
    plt.savefig(out_curva, dpi=300)
    plt.close()
    print(f"\n[Guardado]: {out_curva}")

    # -------------------------------------------------------------------------
    # PARTE 3: Tabla Cuantitativa de Regímenes Radiométricos (W_RMS en Radianes)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("[PARTE 3] Tabla Cuantitativa de Regímenes Radiométricos (W_RMS en rad)")
    print("=" * 60)

    regimenes = [
        {"nombre": "Analítico Limpio",        "params": "Sin ruido ($\\sigma = 0$)",                                                "cfg": {"enabled": False}},
        {"nombre": "Fotocongelado Crítico",   "params": "$t_{\\text{exp}}=0.05$s, $\\Phi=2\\times 10^7$ fot/s",                    "cfg": {"enabled": True, "Phi": 5e8, "t_exp": 0.05, "sigma_read": 30.0}},
        {"nombre": "Nominal Laboratorio",      "params": "$t_{\\text{exp}}=1.00$s, $\\Phi=5\\times 10^8$ fot/s",                  "cfg": {"enabled": True, "Phi": 5e8, "t_exp": 1.00, "sigma_read": 30.0}},
        {"nombre": "Alta Exposición / Sat.",   "params": "$t_{\\text{exp}}=5.00$s, $N_{\\text{FWC}}=30000 e^-$",                   "cfg": {"enabled": True, "Phi": 5e8, "t_exp": 5.00, "sigma_read": 30.0, "fwc": 30000.0}},
    ]

    print(f"\n{'Régimen':<26} | {'Parámetros CMOS':<35} | {'CoG (rad)':<12} | {'v15 (rad)':<12} | {'v25 (rad)':<12}")
    print("-" * 105)

    tabla_latex = []
    for reg in regimenes:
        cogs, v15s, v25s = [], [], []
        for spec in MODOS_EXHAUSTIVOS:
            res = evaluar_caso([spec["mode"]], [spec["amp"]], reg["cfg"], **kw)
            cogs.append(res["CoG"]["w_rms"])
            v25s.append(res["SpotNet-v25"]["w_rms"])
            v15s.append(res.get("SpotNet-v15", {}).get("w_rms", 0.0))

        cog_rad = np.mean(cogs)
        v25_rad = np.mean(v25s)
        v15_rad = np.mean(v15s)

        print(f"{reg['nombre']:<26} | {reg['params']:<35} | {cog_rad:8.4f} rad | {v15_rad:8.4f} rad | {v25_rad:8.4f} rad")
        tabla_latex.append(
            f"{reg['nombre']} & {reg['params']} & {cog_rad:.4f}\\,rad & {v15_rad:.4f}\\,rad & \\textbf{{{v25_rad:.4f}\\,rad}} \\\\"
        )

    print("\n" + "=" * 60)
    print(" CÓDIGO LATEX LISTO PARA LA TABLA 5.4:")
    print("=" * 60)
    print("\\begin{table}[H]")
    print("\\centering")
    print("\\caption{Error residual de frente de onda ($W_{\\text{RMS}}$) promedio bajo distintos regímenes radiométricos y de ruido CMOS.}")
    print("\\label{tab:cmos_noise_robustness}")
    print("\\small")
    print("\\begin{tabular}{lcccc}")
    print("\\hline")
    print("\\textbf{Régimen Radiométrico} & \\textbf{Parámetros CMOS} & \\textbf{CoG (rad)} & \\textbf{SpotNet-v15 (rad)} & \\textbf{SpotNet-v25 (rad)} \\\\ \\hline")
    for row in tabla_latex:
        print(row)
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")
    print("\\label{tab:cmos_noise_robustness}")
    print("\\small")
    print("\\begin{tabular}{lcccc}")
    print("\\hline")
    print("\\textbf{Régimen Radiométrico} & \\textbf{Parámetros CMOS} & \\textbf{CoG (px)} & \\textbf{SpotNet-v15 (px)} & \\textbf{SpotNet-v25 (px)} \\\\ \\hline")
    for row in tabla_latex:
        print(row)
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")
    print("\n" + "=" * 86)


if __name__ == '__main__':
    main()

