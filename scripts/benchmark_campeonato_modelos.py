"""
scripts/benchmark_campeonato_modelos.py

Campeonato Definitivo y Exhaustivo de Modelos SpotNet vs CoG:
  - Evalúa todos los modelos disponibles en inferencia/ (v15, v23, v24, v25, v28, v29, v30, v31, v32) vs CoG.
  - TODOS los casos con PATCHNET dinámico activo (pipeline de dos etapas: PatchNet -> SpotNet).
  - NO guarda imágenes en disco por defecto (solo muestra en pantalla con --show).
  - Cobertura exhaustiva en 4 Regímenes:
      1. Modos Puros Suaves (Z2 a Z10, amplitudes moderadas).
      2. Modos Puros Fuertes / Límite Físico (Z2 a Z10, amplitudes de estrés crítico).
      3. Batería Extensa de Aberraciones Combinadas y Multimodales:
         - Clásicas: Astigmatismo + Coma (Z6+Z8), Defocus + Trefoil (Z4+Z9), Tilt + Coma (Z3+Z7).
         - Casos de colisión extrema / desborde (Reporte 17: Z3+Z6+Z8).
         - Muestras estocásticas de Turbulencia de Kolmogorov (D/r0 = 2, 4, 6, 8) con semillas fijas.
      4. Batería de Ruido CMOS:
         - Limpio analítico (sin ruido).
         - Ruido de laboratorio nominal (t_exp = 1.0s, Phi = 5e8 fot/s).
         - Ruido crítico de fotocongelado (t_exp = 0.05s, Phi = 2e7 fot/s).
  - Genera una tabla de datos completa y ranking cuantitativo ponderado para el capítulo de resultados de la tesis.

Uso:
  python scripts/benchmark_campeonato_modelos.py
  python scripts/benchmark_campeonato_modelos.py --show
  python scripts/benchmark_campeonato_modelos.py --quick
"""

import os
import sys
import argparse
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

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
    zernike_noll_derivatives,
    zernike_noll_derivatives_cartesian,
    zernike_noll_basis,
    zernike_noll_radial_orders
)
from functions.rms_phase_error import rms_phase_error
from inferencia.model_spotnet_5C import SpotNet5C


# Lista de modelos a competir
MODELS_LIST = [
    {"id": "v15", "file": "inferencia/spotnet_model_v15.pth", "label": "SpotNet-v15 (Base Ruido)"},
    {"id": "v23", "file": "inferencia/spotnet_model_v23.pth", "label": "SpotNet-v23 (Fine-tune 5k)"},
    {"id": "v24", "file": "inferencia/spotnet_model_v24.pth", "label": "SpotNet-v24 (Fine-tune 10k)"},
    {"id": "v25", "file": "inferencia/spotnet_model_v25.pth", "label": "SpotNet-v25 (Fine-tune 20k)"},
    {"id": "v30", "file": "inferencia/spotnet_model_v30.pth", "label": "SpotNet-v30 (FT 30k Balance)"},
    {"id": "v33", "file": "inferencia/spotnet_model_v33.pth", "label": "SpotNet-v33 (Pulido Quirúrgico 4k)"},
    {"id": "v34", "file": "inferencia/spotnet_model_v34.pth", "label": "SpotNet-v34 (Replay Buffer 8k)"},
]


def load_all_models(device):
    """Carga todos los modelos SpotNet en VRAM para inferencia ultrarrápida."""
    loaded = {}
    for m in MODELS_LIST:
        p = os.path.join(base_dir, m["file"])
        if os.path.exists(p):
            net = SpotNet5C().to(device)
            state = torch.load(p, map_location=device)
            net.load_state_dict(state)
            net.eval()
            loaded[m["id"]] = net
            print(f"  [Cargado]: {m['label']} desde {m['file']}")
        else:
            print(f"  [Aviso]: No se encontró {m['file']}, se omitirá.")
    return loaded


def evaluate_single_case(
    case_name,
    zernike_modes,
    zernike_amps_lambda,
    noise_config,
    ref_data,
    A_recon,
    Zgrid,
    rhor_thetar_eval,
    mask_eval,
    loaded_models,
    device,
    patch_size=128,
    win_cog=16
):
    """
    Simula un frente de onda (puro o combinado), propaga, inyecta ruido según config,
    aplica PatchNet dinámico a TODOS, y calcula RMSE para CoG y cada modelo SpotNet.
    """
    ref_centroids = ref_data['ref_centroids']
    cx_list       = ref_data['cx_list']
    cy_list       = ref_data['cy_list']
    idx_central   = int(ref_data['idx_central'])
    Nsq           = int(ref_data['Nsq'])
    px            = float(ref_data['px'])
    py            = float(ref_data['py'])
    nx            = float(ref_data['nx'])
    ny            = float(ref_data['ny'])
    s             = float(ref_data['s'])
    l             = int(ref_data['l']) if 'l' in ref_data else 1
    R             = int(ref_data['R'])
    total_w       = float(ref_data['total_w'])
    pad_factor    = float(ref_data['pad_factor'])
    Rnorm         = total_w / 2.0

    # Grid pupilar
    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    # 1. Fase instrumental ideal
    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    # 2. Inyección de aberración (vectorial/multimodal)
    Zab = np.zeros(rho.shape, dtype=float)
    for m, a in zip(zernike_modes, zernike_amps_lambda):
        Zab += a * zernike_noll_single_mode(rho, theta, m)
    Zab[rho > 1] = 0

    phase_ab = phase_total.copy()
    phase_ab[mask_total] += 2.0 * np.pi * Zab[mask_total]
    phase_wrapped = np.mod(phase_ab, 2.0 * np.pi)
    Uin = mask_total * np.exp(1j * phase_wrapped)

    # Fase verdadera inyectada en la grilla de evaluación de 200x200
    rhor, thetar = rhor_thetar_eval
    Zab_eval = np.zeros(rhor.shape, dtype=float)
    for m, a in zip(zernike_modes, zernike_amps_lambda):
        Zab_eval += a * zernike_noll_single_mode(rhor, thetar, m)
    Zab_eval[rhor > 1] = 0
    phi_in = 2.0 * np.pi * Zab_eval
    phi_in[~mask_eval] = np.nan

    # 3. Propagación al plano de Fourier
    If, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    # 4. Inyección de Ruido CMOS
    if noise_config["enabled"]:
        If = apply_detector_noise(
            If,
            Phi=noise_config["Phi"],
            t_exp=noise_config["t_exp"],
            eta=0.7,
            sigma_read=noise_config["sigma_read"],
            N_FWC=30000.0
        )

    # 5. Pre-Tracking DINÁMICO UNIVERSAL CON PATCHNET
    dynamic_centers, _ = pretrack_vortex_patchnet(If, ref_centroids)

    # 6. Evaluación CoG sobre dynamic_centers
    cog_c = locate_weighted_centroids(If, ax_list, ay_list, Nx_pad, Ny_pad, win_cog, override_centers=dynamic_centers)
    delta_cog = cog_c - ref_centroids
    s_meas_cog = np.concatenate([
        2.0 * np.pi * delta_cog[:, 1] / Nx_pad,
        2.0 * np.pi * delta_cog[:, 0] / Ny_pad
    ])
    z_cog, _, _, _ = np.linalg.lstsq(A_recon, s_meas_cog, rcond=None)
    Wrec_cog = np.sum(Zgrid * z_cog.reshape(1, 1, 10), axis=2)
    Wrec_cog[~mask_eval] = np.nan
    rmse_cog, _, _ = rms_phase_error(phi_in, Wrec_cog, mask=mask_eval, remove_piston=True)

    results = {
        "Caso": case_name,
        "CoG": float(rmse_cog)
    }

    # 7. Evaluación de cada modelo SpotNet sobre dynamic_centers
    for m_id, model_net in loaded_models.items():
        snet_c = locate_spotnet_centroids(
            If, ax_list, ay_list, Nx_pad, Ny_pad,
            patch_size=patch_size,
            model=model_net,
            device=device,
            override_centers=dynamic_centers
        )
        delta_snet = snet_c - ref_centroids
        s_meas_snet = np.concatenate([
            2.0 * np.pi * delta_snet[:, 1] / Nx_pad,
            2.0 * np.pi * delta_snet[:, 0] / Ny_pad
        ])
        z_snet, _, _, _ = np.linalg.lstsq(A_recon, s_meas_snet, rcond=None)
        Wrec_snet = np.sum(Zgrid * z_snet.reshape(1, 1, 10), axis=2)
        Wrec_snet[~mask_eval] = np.nan
        rmse_snet, _, _ = rms_phase_error(phi_in, Wrec_snet, mask=mask_eval, remove_piston=True)
        results[m_id] = float(rmse_snet)

    return results


def build_test_suite(quick=False):
    """
    Construye la suite completa y exhaustiva de pruebas:
      - 9 Modos Puros Suaves (Limpio y con Ruido Nominal).
      - 9 Modos Puros Fuertes / Límite Físico (Limpio y con Ruido Nominal).
      - Múltiples Aberraciones Combinadas Clásicas.
      - Múltiples Casos Multimodales de Turbulencia Kolmogorov (D/r0 = 2, 4, 6, 8).
      - Pruebas de Estrés de Ruido de Fotocongelado (t_exp = 0.05s).
    """
    suite = []

    # Ruido estándar y limpio
    noise_clean = {"enabled": False}
    noise_nom   = {"enabled": True, "Phi": 5e8, "t_exp": 1.0,  "sigma_read": 30.0}
    noise_ext   = {"enabled": True, "Phi": 2e7, "t_exp": 0.05, "sigma_read": 30.0}

    # Amplitudes suaves y fuertes por modo
    pure_specs = {
        2:  {"name": "Tip X",       "suave": 1.0, "fuerte": 3.5},
        3:  {"name": "Tilt Y",      "suave": 1.0, "fuerte": 3.5},
        4:  {"name": "Defocus",     "suave": 0.8, "fuerte": 2.5},
        5:  {"name": "Astig. Obl.", "suave": 0.8, "fuerte": 2.0},
        6:  {"name": "Astig. Vert.","suave": 0.8, "fuerte": 2.0},
        7:  {"name": "Coma Horiz.", "suave": 0.4, "fuerte": 1.25},
        8:  {"name": "Coma Vert.",  "suave": 0.4, "fuerte": 1.25},
        9:  {"name": "Trefoil Obl.","suave": 0.3, "fuerte": 1.0},
        10: {"name": "Trefoil Vert.","suave": 0.3, "fuerte": 1.0},
    }

    # --- 1. MODOS PUROS SUAVES (Sin Ruido y Con Ruido) ---
    for m, spec in pure_specs.items():
        suite.append({
            "name": f"Puro Suave Z{m} ({spec['name']}) [Limpio]",
            "category": "Puros Suaves (Limpio)",
            "modes": [m],
            "amps": [spec["suave"]],
            "noise": noise_clean
        })
        if not quick:
            suite.append({
                "name": f"Puro Suave Z{m} ({spec['name']}) [Ruido Nom]",
                "category": "Puros Suaves (Ruido)",
                "modes": [m],
                "amps": [spec["suave"]],
                "noise": noise_nom
            })

    # --- 2. MODOS PUROS FUERTES / ESTRÉS (Sin Ruido y Con Ruido) ---
    for m, spec in pure_specs.items():
        suite.append({
            "name": f"Puro Fuerte Z{m} ({spec['name']}) [Limpio]",
            "category": "Puros Fuertes (Limpio)",
            "modes": [m],
            "amps": [spec["fuerte"]],
            "noise": noise_clean
        })
        suite.append({
            "name": f"Puro Fuerte Z{m} ({spec['name']}) [Ruido Nom]",
            "category": "Puros Fuertes (Ruido)",
            "modes": [m],
            "amps": [spec["fuerte"]],
            "noise": noise_nom
        })

    # --- 3. BATERÍA EXTENSA DE ABERRACIONES COMBINADAS ---
    combinadas = [
        {"name": "Comb 1: Astig + Coma (Z6=1.5λ, Z8=0.8λ)", "modes": [6, 8], "amps": [1.5, 0.8]},
        {"name": "Comb 2: Defocus + Astig Obl (Z4=1.2λ, Z5=1.0λ)", "modes": [4, 5], "amps": [1.2, 1.0]},
        {"name": "Comb 3: Tilt + Coma Horiz (Z3=2.0λ, Z7=0.8λ)", "modes": [3, 7], "amps": [2.0, 0.8]},
        {"name": "Comb 4: Defocus + Trefoil (Z4=1.5λ, Z9=0.6λ)", "modes": [4, 9], "amps": [1.5, 0.6]},
        {"name": "Comb 5: Clásica Óptica (Z4=1.0λ, Z6=0.8λ, Z8=0.6λ)", "modes": [4, 6, 8], "amps": [1.0, 0.8, 0.6]},
        {"name": "Comb 6: Asimetría Crítica (Z7=0.7λ, Z8=0.9λ, Z9=0.5λ)", "modes": [7, 8, 9], "amps": [0.7, 0.9, 0.5]},
        {"name": "Comb 7: Desborde y Colisión Extrema (Rep. 17)", "modes": [3, 6, 8], "amps": [-3.5, 2.5, 3.5]},
    ]
    for c in combinadas:
        suite.append({
            "name": f"{c['name']} [Limpio]",
            "category": "Combinadas (Limpio)",
            "modes": c["modes"],
            "amps": c["amps"],
            "noise": noise_clean
        })
        suite.append({
            "name": f"{c['name']} [Ruido Nom]",
            "category": "Combinadas (Ruido)",
            "modes": c["modes"],
            "amps": c["amps"],
            "noise": noise_nom
        })

    # --- 4. MULTIMODALES KOLMOGOROV (D/r0 = 2, 4, 6, 8) ---
    radial_orders = zernike_noll_radial_orders(10)
    decay = (radial_orders + 1.0) ** (-11.0 / 6.0)
    
    seeds = [101, 202, 303, 404] if not quick else [101, 202]
    d_r0_list = [2.5, 4.5, 6.5, 8.0] if not quick else [3.0, 6.0]

    for d_r0, seed in zip(d_r0_list, seeds):
        rng = np.random.RandomState(seed)
        # Generar vector Kolmogorov para Z2..Z10
        raw_amps = rng.randn(9) * decay[1:10]
        # Escalar a la severidad de turbulencia D/r0
        scaled_amps = raw_amps * (d_r0 / 3.0) * 0.8
        suite.append({
            "name": f"Kolmogorov D/r0={d_r0:.1f} (Seed {seed}) [Ruido Nom]",
            "category": "Turbulencia Kolmogorov",
            "modes": list(range(2, 11)),
            "amps": scaled_amps.tolist(),
            "noise": noise_nom
        })

    # --- 5. RUIDO EXTREMO DE FOTOCONGELADO (t_exp = 0.05s) ---
    casos_ruido_extremo = [
        {"name": "Ruido Extremo: Defocus Z4 (1.5λ, t_exp=0.05s)", "modes": [4], "amps": [1.5]},
        {"name": "Ruido Extremo: Coma Vert Z8 (1.0λ, t_exp=0.05s)", "modes": [8], "amps": [1.0]},
        {"name": "Ruido Extremo: Triple Mezcla Z4+Z6+Z8 (t_exp=0.05s)", "modes": [4, 6, 8], "amps": [1.0, 0.8, 0.6]},
    ]
    for cre in casos_ruido_extremo:
        suite.append({
            "name": cre["name"],
            "category": "Estrés de Ruido Extremo",
            "modes": cre["modes"],
            "amps": cre["amps"],
            "noise": noise_ext
        })

    return suite


def main():
    parser = argparse.ArgumentParser(description="Campeonato Definitivo de Modelos SpotNet vs CoG.")
    parser.add_argument('--show', action='store_true', help="Muestra los gráficos comparativos y rankings interactivos en pantalla (sin guardar imágenes en disco).")
    parser.add_argument('--quick', action='store_true', help="Ejecuta una versión reducida más rápida para verificación preliminar.")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*95}")
    print(f"{'CAMPEONATO DEFINITIVO DE MODELOS SPOTNET VS CoG':^95}")
    print(f"{'Dispositivo de Cómputo: ' + str(device).upper():^95}")
    print(f"{'Todos los casos evaluados con PRE-TRACKING DINÁMICO (PatchNet)':^95}")
    print(f"{'='*95}\n")

    # 1. Cargar archivo de referencia
    ref_file = os.path.join(base_dir, 'ref_data.npz')
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"No se encontró {ref_file}")
    ref_data = np.load(ref_file)

    cx_list = ref_data['cx_list']
    cy_list = ref_data['cy_list']
    total_w = float(ref_data['total_w'])
    Rnorm   = total_w / 2.0

    xr = np.linspace(-Rnorm, Rnorm, 200)
    yr = np.linspace(-Rnorm, Rnorm, 200)
    xr_grid, yr_grid = np.meshgrid(xr, yr)
    rhor = np.sqrt(xr_grid**2 + yr_grid**2) / Rnorm
    thetar = np.arctan2(yr_grid, xr_grid)
    mask_eval = rhor <= 1.0

    Zgrid = zernike_noll_basis(rhor, thetar)
    A_recon = zernike_noll_derivatives_cartesian(cx_list, cy_list, Rnorm)

    # 2. Cargar todos los modelos en GPU
    print("[1/3] Cargando modelos candidatos en memoria...")
    loaded_models = load_all_models(device)

    # 3. Construir la suite de pruebas
    test_suite = build_test_suite(quick=args.quick)
    print(f"\n[2/3] Suite construida: {len(test_suite)} pruebas exhaustivas en 5 categorías.")

    # 4. Ejecutar el Campeonato
    print("\n[3/3] Ejecutando batería de pruebas...")
    records = []
    t_start = time.time()

    for idx, test in enumerate(test_suite, 1):
        t0 = time.time()
        res = evaluate_single_case(
            case_name=test["name"],
            zernike_modes=test["modes"],
            zernike_amps_lambda=test["amps"],
            noise_config=test["noise"],
            ref_data=ref_data,
            A_recon=A_recon,
            Zgrid=Zgrid,
            rhor_thetar_eval=(rhor, thetar),
            mask_eval=mask_eval,
            loaded_models=loaded_models,
            device=device
        )
        res["Categoría"] = test["category"]
        records.append(res)
        dt = time.time() - t0
        print(f"  [{idx:02d}/{len(test_suite):02d}] {test['name'][:55]:<55} | CoG: {res['CoG']:.4f} rad | dt: {dt:.1f}s")

    total_time = time.time() - t_start
    print(f"\nCampeonato finalizado en {total_time/60.0:.2f} minutos.")

    # 5. Análisis y Procesamiento de Resultados
    df = pd.DataFrame(records)
    # Reordenar columnas: Caso, Categoría, CoG, modelos...
    model_keys = list(loaded_models.keys())
    cols_order = ["Caso", "Categoría", "CoG"] + model_keys
    df = df[cols_order]

    # Guardar CSV de respaldo de datos numéricos (sin imágenes)
    csv_path = os.path.join(base_dir, "resultados_campeonato_modelos.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[Datos numéricos exportados a CSV]: {csv_path}")

    # 6. Tabla Resumen por Categoría (RMSE Promedio en Radianes)
    cat_summary = df.groupby("Categoría")[["CoG"] + model_keys].mean()

    print("\n" + "="*95)
    print(f"{'RESUMEN PROMEDIO DE RMSE (rad) POR CATEGORÍA':^95}")
    print("="*95)
    print(cat_summary.to_string())
    print("="*95)

    # 7. Cálculo del RANKING POR VICTORIAS EN CATEGORÍAS (Criterio Olímpico por Categoría)
    cat_winners = cat_summary.idxmin(axis=1)
    win_counts = cat_winners.value_counts()
    
    # Asegurar que todos los modelos figuren en la tabla aunque tengan 0 victorias
    all_competitors = ["CoG"] + model_keys
    cat_wins_dict = {m: int(win_counts.get(m, 0)) for m in all_competitors}

    # Desglose de ganadores por categoría
    print("\n" + "="*80)
    print(f"{'🏅 MEDALLERO DE CATEGORÍAS GANADAS (CAMPEÓN POR ÁREAS) 🏅':^80}")
    print("="*80)
    for cat_name, winner in cat_winners.items():
        val = cat_summary.loc[cat_name, winner]
        print(f"  • {cat_name:<30} -> 🏆 Ganador: {winner:<5} ({val:.4f} rad)")

    # Tabla de Ranking por Categorías Ganadas
    rank_cat_df = pd.DataFrame([
        {"Método / Modelo": m, "Categorías Ganadas": cat_wins_dict[m], "RMSE Promedio": cat_summary[m].mean()}
        for m in all_competitors
    ])
    # Ordenar por categorías ganadas (descendente) y luego por RMSE promedio (ascendente) para desempates
    rank_cat_df = rank_cat_df.sort_values(by=["Categorías Ganadas", "RMSE Promedio"], ascending=[False, True]).reset_index(drop=True)
    rank_cat_df["Posición"] = rank_cat_df.index + 1

    print("\n" + "="*80)
    print(f"{'🏆 RANKING DEFINITIVO POR CATEGORÍAS GANADAS 🏆':^80}")
    print("="*80)
    print(rank_cat_df[["Posición", "Método / Modelo", "Categorías Ganadas", "RMSE Promedio"]].to_string(index=False))
    print("="*80 + "\n")

    campeon = rank_cat_df.iloc[0]["Método / Modelo"]
    print(f"🌟 EL MODELO DEFINITIVO POR CATEGORÍAS ES: 【 {campeon.upper()} 】 🌟\n")

    # 8. Visualización Interactiva (--show) SIN GUARDAR EN MEMORIA
    if args.show:
        print("[Visualización Interactiva]: Abriendo panel de gráficos en pantalla (--show)...")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        # Gráfico 1: Ranking General de Victorias por Categoría
        colores = ['gray' if m == 'CoG' else ('gold' if m == campeon else 'steelblue') for m in rank_cat_df["Método / Modelo"]]
        bars = ax1.barh(rank_cat_df["Método / Modelo"][::-1], rank_cat_df["Categorías Ganadas"][::-1], color=colores[::-1], edgecolor='black')
        ax1.set_xlabel("RMSE Ponderado de Frente de Onda (rad) [Menor es Mejor]", fontweight='bold')
        ax1.set_title("Ranking General Ponderado de Precisión Modal y Ruido", fontsize=12, fontweight='bold')
        ax1.grid(True, linestyle=':', alpha=0.6, axis='x')
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + 0.005, bar.get_y() + bar.get_height()/2.0, f"{w:.4f} rad", va='center', fontsize=9, fontweight='bold')

        # Gráfico 2: Desempeño por Categoría Clave (Comparativa CoG vs Top 3)
        top_candidates = rank_df["Método / Modelo"].head(4).tolist()
        cat_plot_df = cat_summary[top_candidates]
        cat_plot_df.plot(kind='bar', ax=ax2, colormap='viridis', edgecolor='black')
        ax2.set_ylabel("RMSE Promedio (rad)", fontweight='bold')
        ax2.set_title("Comparativa de RMSE en Regímenes Críticos (Top Candidatos)", fontsize=12, fontweight='bold')
        ax2.set_xticklabels(cat_plot_df.index, rotation=35, ha='right', fontsize=9)
        ax2.grid(True, linestyle=':', alpha=0.6, axis='y')
        ax2.legend(title="Modelos", fontsize=9)

        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    main()
