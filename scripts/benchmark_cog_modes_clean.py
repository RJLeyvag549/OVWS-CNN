"""
scripts/benchmark_cog_modes_clean.py

Evalúa la precisión y límite físico del estimador clásico Centro de Gravedad (CoG)
a través de TODOS los modos de Zernike (Z2 a Z10) en un campo óptico ANALÍTICO LIMPIO (sin ruido CMOS).

Permite determinar:
1. En qué modos CoG funciona con precisión analítica casi perfecta.
2. En qué modos CoG colapsa o sufre errores sistemáticos por asimetría azimutal del anillo de vórtice (ej. Coma Z7/Z8 o Trefoil Z9/Z10).
3. Ranking ordenado de los modos mejor y peor reconstruidos por CoG.

Uso:
    python scripts/benchmark_cog_modes_clean.py
    python scripts/benchmark_cog_modes_clean.py --amp 1.0
    python scripts/benchmark_cog_modes_clean.py --sweep
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from functions.subaperture_grating_phase import subaperture_grating_phase
from functions.propagate_fourier_plane import propagate_fourier_plane
from functions.locate_weighted_centroids import locate_weighted_centroids
from functions.zernike_noll import (
    zernike_noll_single_mode,
    zernike_noll_basis,
    zernike_noll_derivatives,
    zernike_noll_radial_orders
)
from functions.rms_phase_error import rms_phase_error
from functions.pretrack_vortex_patchnet import pretrack_vortex_patchnet


MODES_DICT = {
    2:  {"name": "Tip (Inclinación X)",      "symbol": "Z2",  "order": 1, "amp_sweep_max": 4.0},
    3:  {"name": "Tilt (Inclinación Y)",     "symbol": "Z3",  "order": 1, "amp_sweep_max": 4.0},
    4:  {"name": "Defocus (Desenfoque)",     "symbol": "Z4",  "order": 2, "amp_sweep_max": 3.0},
    5:  {"name": "Astigmatismo Oblicuo",     "symbol": "Z5",  "order": 2, "amp_sweep_max": 2.5},
    6:  {"name": "Astigmatismo Vertical",    "symbol": "Z6",  "order": 2, "amp_sweep_max": 2.5},
    7:  {"name": "Coma Horizontal",          "symbol": "Z7",  "order": 3, "amp_sweep_max": 1.8},
    8:  {"name": "Coma Vertical",            "symbol": "Z8",  "order": 3, "amp_sweep_max": 1.8},
    9:  {"name": "Trefoil Oblicuo",          "symbol": "Z9",  "order": 3, "amp_sweep_max": 1.5},
    10: {"name": "Trefoil Vertical",         "symbol": "Z10", "order": 3, "amp_sweep_max": 1.5},
}


def evaluate_cog_for_mode(mode_noll, amp_lambda, ref_data, A_recon, Zgrid, mask_pupil_eval, use_patchnet=True):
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
    win           = int(ref_data['win'])
    Rnorm         = total_w / 2.0

    x = np.arange(-Nsq / 2, Nsq / 2)
    y = np.arange(-Nsq / 2, Nsq / 2)
    X, Y = np.meshgrid(x, y)
    rho = np.sqrt(X**2 + Y**2) / Rnorm
    theta = np.arctan2(Y, X)

    phase_total, mask_total, ax_list, ay_list = subaperture_grating_phase(
        X, Y, cx_list, cy_list, idx_central, R, nx, ny, s, px, py, l
    )

    Zab = amp_lambda * zernike_noll_single_mode(rho, theta, mode_noll)
    Zab[rho > 1] = 0.0
    phi_ab = 2.0 * np.pi * Zab
    phase_total[mask_total] += phi_ab[mask_total]
    phase_wrapped = np.mod(phase_total, 2.0 * np.pi)
    Uin = mask_total * np.exp(1j * phase_wrapped)

    If_clean, Nx_pad, Ny_pad = propagate_fourier_plane(Uin, pad_factor)

    phi_in = amp_lambda * Zgrid[..., mode_noll - 1] * (2.0 * np.pi)
    phi_in[~mask_pupil_eval] = np.nan

    if use_patchnet:
        dynamic_centers, _ = pretrack_vortex_patchnet(If_clean, ref_centroids)
        center_coords = dynamic_centers
    else:
        center_coords = ref_centroids

    meas_cog = locate_weighted_centroids(
        If_clean,
        ax_list=ax_list,
        ay_list=ay_list,
        Nx_pad=Nx_pad,
        Ny_pad=Ny_pad,
        win=win,
        override_centers=center_coords
    )

    delta_cog = meas_cog - ref_centroids
    dWdx_cog = 2.0 * np.pi * delta_cog[:, 1] / Nx_pad
    dWdy_cog = 2.0 * np.pi * delta_cog[:, 0] / Ny_pad
    s_cog = np.concatenate([dWdx_cog, dWdy_cog])

    z_cog_rad, _, _, _ = np.linalg.lstsq(A_recon, s_cog, rcond=None)
    Wrec_cog = np.sum(Zgrid * z_cog_rad.reshape(1, 1, 10), axis=2)
    Wrec_cog[~mask_pupil_eval] = np.nan

    rmse_rad, _, _ = rms_phase_error(phi_in, Wrec_cog, mask=mask_pupil_eval, remove_piston=True)
    rmse_rad = float(rmse_rad)

    z_est_mode = z_cog_rad[mode_noll - 1]
    z_true_mode = amp_lambda * 2.0 * np.pi
    err_rel_pct = abs(z_est_mode - z_true_mode) / abs(z_true_mode) * 100.0 if abs(z_true_mode) > 1e-9 else 0.0

    return rmse_rad, float(z_est_mode), float(z_true_mode), err_rel_pct


def main():
    parser = argparse.ArgumentParser(description="Evalúa qué modos de Zernike reconstruye mejor CoG sin ruido.")
    parser.add_argument('--amp', type=float, default=None, help="Amplitud fija en lambda para todos los modos (ej. 1.0). Si se omite, se usa la escala justa por orden.")
    parser.add_argument('--scale', type=str, default='kolmogorov', choices=['kolmogorov', 'sweep_max', 'fixed'], help="Criterio de escala: 'kolmogorov' (n+1)^(-11/6), 'sweep_max' (rango dinámico del sensor), o 'fixed'")
    parser.add_argument('--base_amp', type=float, default=2.0, help="Amplitud base para Tip/Tilt (orden 1) en lambda (default 2.0 lambda)")
    parser.add_argument('--no_pretrack', action='store_true', help="Usa centrado estático puro (sin PatchNet)")
    args = parser.parse_args()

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
    mask_pupil_eval = rhor <= 1.0

    Zgrid = zernike_noll_basis(rhor, thetar)
    A_recon = zernike_noll_derivatives(cx_list, cy_list, Rnorm)

    radial_order_n = zernike_noll_radial_orders(num_modes=10)
    mode_decay = (radial_order_n + 1.0) ** (-11.0 / 6.0)

    # Calcular amplitud justa para cada modo
    target_amps = {}
    if args.amp is not None:
        criterio_desc = f"Amplitud FIJA IDÉNTICA = {args.amp:.2f} lambda"
        for m in MODES_DICT.keys():
            target_amps[m] = args.amp
    elif args.scale == 'kolmogorov':
        base_factor = args.base_amp / mode_decay[1]
        criterio_desc = f"Escalamiento FÍSICO JUSTO según Ley de Kolmogorov (n+1)^(-11/6) [Base Tip/Tilt = {args.base_amp:.2f}λ]"
        for m in MODES_DICT.keys():
            target_amps[m] = round(float(base_factor * mode_decay[m - 1]), 3)
    elif args.scale == 'sweep_max':
        criterio_desc = f"Escalamiento JUSTO según Límite de Rango Dinámico del Sensor (sweep_max)"
        for m in MODES_DICT.keys():
            target_amps[m] = MODES_DICT[m]["amp_sweep_max"]

    use_patchnet = not args.no_pretrack

    print(f"\n{'='*105}")
    print(f"   EVALUACIÓN DE EXACTITUD DE CoG POR MODO DE ZERNIKE (CAMPO LIMPIO / SIN RUIDO)")
    print(f"{'='*105}")
    print(f"  Criterio de Amplitud:    {criterio_desc}")
    print(f"  Pre-tracking:            {'PatchNet (Dinámico)' if use_patchnet else 'Ninguno (Estático puro)'}")
    print(f"  Condición del Detector:  Campo analítico de Fraunhofer ideal (Sin ruido Poisson ni de lectura)")
    print(f"{'='*105}\n")

    results = []
    for m, info in MODES_DICT.items():
        amp_m = target_amps[m]
        rmse, z_est, z_true, err_pct = evaluate_cog_for_mode(
            m, amp_m, ref_data, A_recon, Zgrid, mask_pupil_eval, use_patchnet=use_patchnet
        )
        results.append({
            "mode": m,
            "symbol": info["symbol"],
            "name": info["name"],
            "order": info["order"],
            "amp_eval": amp_m,
            "rmse_rad": rmse,
            "rmse_waves": rmse / (2.0 * np.pi),
            "z_est": z_est,
            "z_true": z_true,
            "err_pct": err_pct
        })

    # Ordenar de mejor a peor según RMSE de fase
    results.sort(key=lambda x: x["rmse_rad"])

    print(f"{'Rank':<5} | {'Modo':<5} | {'Nombre del Modo':<24} | {'Orden':<6} | {'Amp (λ)':<8} | {'RMSE (rad)':<12} | {'RMSE (waves)':<12} | {'Error Modal Relativo'}")
    print("-" * 105)
    for rank, r in enumerate(results, 1):
        calif = " ⭐ (Excelente)" if r["rmse_rad"] < 0.02 else (" ⚠️ (Colapso/Degradado)" if r["rmse_rad"] > 0.08 else "")
        print(f"{rank:<5} | {r['symbol']:<5} | {r['name']:<24} | {r['order']:<6} | {r['amp_eval']:<8.3f} | {r['rmse_rad']:<12.5f} | {r['rmse_waves']:<12.5f} | {r['err_pct']:<7.2f}%{calif}")
    print("-" * 105)

    best = results[0]
    worst = results[-1]
    print(f"\n🏆 MODO MEJOR PREDICHO POR CoG: {best['symbol']} ({best['name']}) a {best['amp_eval']}λ con RMSE = {best['rmse_rad']:.5f} rad")
    print(f"❌ MODO PEOR PREDICHO POR CoG:  {worst['symbol']} ({worst['name']}) a {worst['amp_eval']}λ con RMSE = {worst['rmse_rad']:.5f} rad")
    print(f"   (Relación de error peor/mejor: {worst['rmse_rad'] / max(best['rmse_rad'], 1e-6):.1f}x)\n")


if __name__ == '__main__':
    main()

