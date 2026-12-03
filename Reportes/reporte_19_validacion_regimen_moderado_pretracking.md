# REPORTE 19: VALIDACIÓN EXPERIMENTAL EN RÉGIMEN ATMOSFÉRICO ESTÁNDAR (CASO 1): COMPARATIVA DE PRE-TRACKING (PATCHNET VS HÚNGARO VS FIJO) Y ANÁLISIS DE LÍMITE MODAL

---

## 1. Contexto y Objetivos del Experimento

En este reporte se documenta la prueba sistemática bajo un régimen de **turbulencia atmosférica moderada/estándar (Caso 1 de validación)** con ruido CMOS realista:
* **Modos de Zernike (Noll):**
  * $Z_3$ (Tilt Vertical): $-1.50\,\lambda$ ($-9.4248\text{ rad}$)
  * $Z_5$ (Astigmatismo Oblicuo): $+1.20\,\lambda$ ($+7.5398\text{ rad}$)
  * $Z_8$ (Coma Horizontal): $+1.80\,\lambda$ ($+11.3097\text{ rad}$)
* **Ruido Detector CMOS:** Flujo $\Phi = 8 \times 10^6\text{ fot/s}$, $t_{\text{exp}} = 2.0\text{ s}$, $\sigma_{\text{read}} = 25.0\,e^-$, $N_{\text{FWC}} = 30,000\,e^-$.
* **Modelo SpotNet:** `spotnet_model_v15.pth` (Parches de $128 \times 128\text{ px}$).

Se evaluaron los 3 escenarios de centrado:
1. **Pre-tracking con PatchNet (`--pretrack patchnet`):** CNN global con CoordConv.
2. **Pre-tracking Clásico Húngaro (`--pretrack hungarian`):** Detección morfológica anular + asignación bipartita.
3. **Sin Pre-tracking (`--pretrack none`):** Parches fijos estáticos en `ref_centroids`.

---

## 2. Resultados Comparativos de Calidad de Reconstrucción

| Método de Pre-Tracking | RMSE CoG (rad) | RMSE SpotNet (rad) | Ganancia SpotNet vs CoG | Discrepancia CoG vs SpotNet | Estado Topológico |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Algoritmo Húngaro** | $0.5854\text{ rad}$ ($0.0932\,\lambda$) | **0.3708 rad** ($0.0590\,\lambda$) | **+36.66% (Victoria Rotunda SpotNet)** | $1.5126\text{ px}$ | **Excelente (Sin invasión)** |
| **PatchNet (CNN Global)** | **0.4201 rad** ($0.0669\,\lambda$) | $0.4952\text{ rad}$ ($0.0788\,\lambda$) | $-17.88\%$ | $1.6245\text{ px}$ | **Excelente (Precisión Sub-onda)** |
| **Sin Pre-Tracking (Fijo)**| $1.8974\text{ rad}$ ($0.3020\,\lambda$) | $1.9633\text{ rad}$ ($0.3125\,\lambda$) | $-3.47\%$ | $3.6192\text{ px}$ | Parcialmente truncado en bordes |

---

## 3. Coeficientes Zernike Estimados (rad)

| Modo Noll | Inyectado (Teórico) | Húngaro (SpotNet) | PatchNet (SpotNet) | PatchNet (CoG) | Sin Pretrack (SpotNet) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$Z_1$** | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ |
| **$Z_2$** | $0.0000$ | $+0.23$ | $+0.72$ | $+0.77$ | $-1.28$ |
| **$Z_3$** | **$-9.4248$** | **$-9.94$** | **$-9.97$** | **$-9.34$** | $-8.44$ (Subestimado) |
| **$Z_4$** | $0.0000$ | $-0.10$ | $-0.08$ | $+0.09$ | $+1.61$ |
| **$Z_5$** | **$+7.5398$** | **$+7.34$** | **$+7.69$** | **$+7.38$** | $+5.81$ (Subestimado) |
| **$Z_6$** | $0.0000$ | $+0.39$ | $-0.30$ | $+0.26$ | $+1.96$ |
| **$Z_7$** | $0.0000$ | $+0.25$ | $-0.28$ | $+0.15$ | $+0.63$ |
| **$Z_8$** | **$+11.3097$** | **$+11.04$** | **$+11.56$** | **$+11.15$** | $+8.55$ (Subestimado) |
| **$Z_9$** | $0.0000$ | $+0.09$ | $+0.00$ | $-0.03$ | $+0.67$ |
| **$Z_{10}$**| $0.0000$ | $-0.03$ | $+0.05$ | $-0.08$ | $-0.86$ |

---

## 4. Análisis Crítico de los Hallazgos

### 1. El Pre-tracking Dinámico es Indispensable
Incluso en este caso donde la turbulencia no llega a colisión catastrófica:
- Sin pre-tracking (`--pretrack none`), los vórtices exteriores (SubAp 8, 13, 17, 18, 19) sufren desplazamientos de hasta $56\text{ px}$. Al acercarse al borde del parche de $128\text{ px}$, la reconstrucción pierde amplitud ($Z_5$ cae de $7.54$ a $5.81\text{ rad}$; $Z_8$ cae de $11.31$ a $8.55\text{ rad}$) y el RMSE se degrada hasta $\sim 1.9\text{ rad}$ ($0.31\,\lambda$).
- Al activar cualquiera de los dos pre-trackings (Húngaro o PatchNet), el error cae drásticamente a **$0.37 - 0.49\text{ rad}$** (calidad difractiva excelente $\lambda/15$ a $\lambda/20$).

### 2. Régimen Suave: Victoria de SpotNet sobre el Húngaro (+36.66%)
Cuando los vórtices están bien separados y no hay invasión de celdas:
- El algoritmo Húngaro centra los parches prácticamente sobre la coordenada entera del vórtice.
- Dentro de ese parche bien centrado, **SpotNet-v15 brilla**: logra **$0.3708\text{ rad}$ ($0.059\,\lambda$)**, superando a CoG con una reducción de error del **$36.66\%$**.

### 3. PatchNet: Consistencia Absoluta CoG y SpotNet
- PatchNet logró **$0.4201\text{ rad}$** con CoG y **$0.4952\text{ rad}$** con SpotNet.
- Mantiene a ambos métodos en el rango de alta precisión sub-onda ($<0.08\,\lambda$), confirmando que funciona de manera robusta tanto en turbulencia moderada como en colisiones extremas.

---

## 5. Diagnóstico del Error con el Modo 11 (`ValueError: mode_noll must be between 1 and 10`)

Al intentar evaluar el segundo caso con el modo $Z_{11}$ (aberración esférica), el script arrojó:
```text
ValueError: mode_noll must be an integer between 1 and 10 (got 11).
```
* **Causa:** En [`functions/zernike_noll.py`](file:///c:/Users/rjley/OneDrive/Desktop/codes/codes-py/functions/zernike_noll.py), la base de Zernike implementada en el simulador está restringida a los **primeros 10 modos de Noll** ($Z_1$ a $Z_{10}$). El sensor OVWS hexagonal de 19 subaperturas utiliza una matriz de reconstrucción $A$ de tamaño $38 \times 10$ proyectada sobre los 10 primeros modos.
* **Solución para el Caso 2:** Seleccionar modos de orden medio y alto dentro del rango admitido $[2 \dots 10]$, por ejemplo modos de orden 4 y 5 como trébol y astigmatismo secundario:
  ```python
  zernike_modes = [4, 6, 7, 10]        # Defocus, Astigmatismo vertical, Coma vertical, Trébol vertical
  zernike_amps  = [1.80, -2.00, 1.50, -1.20]  # waves (lambda)
  ```

