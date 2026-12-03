# REPORTE 20: VALIDACIÓN EN RÉGIMEN DE ALTA DEFORMACIÓN MULTIFÁSICA (CASO 2): COMPARATIVA DE PRE-TRACKING (PATCHNET VS HÚNGARO VS FIJO)

---

## 1. Parámetros de la Prueba Experimental

* **Modos de Zernike Inyectados (Noll):**
  * $Z_4$ (Defocus): $+1.80\,\lambda$ ($+11.3097\text{ rad}$)
  * $Z_6$ (Astigmatismo Vertical): $-2.00\,\lambda$ ($-12.5664\text{ rad}$)
  * $Z_7$ (Coma Vertical): $+1.50\,\lambda$ ($+9.4248\text{ rad}$)
  * $Z_{10}$ (Trébol Vertical): $-1.20\,\lambda$ ($-7.5398\text{ rad}$)
* **Ruido CMOS:** Flujo $\Phi = 8 \times 10^6\text{ fot/s}$, $t_{\text{exp}} = 2.5\text{ s}$, $\sigma_{\text{read}} = 25.0\,e^-$, $N_{\text{FWC}} = 30,000\,e^-$.
* **Modelo SpotNet:** `spotnet_model_v15.pth` (Parches de $128 \times 128\text{ px}$).

---

## 2. Resultados Comparativos de Calidad de Reconstrucción

| Método de Pre-Tracking | RMSE CoG (rad) | RMSE SpotNet (rad) | Discrepancia CoG vs SpotNet | Calidad en Ondas ($\lambda$) | Comportamiento |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Algoritmo Húngaro** | **0.0304 rad** | **0.1537 rad** | **0.4226 px** | $\lambda / 200$ (CoG) \| $\lambda / 40$ (SpotNet) | **Récord Absoluto de Exactitud** |
| **PatchNet (CNN Global)** | **0.1847 rad** | **0.2010 rad** | **0.7978 px** | $\lambda / 34$ (CoG) \| $\lambda / 31$ (SpotNet) | **Excelente y Estable** |
| **Sin Pre-Tracking (Fijo)**| $1.2598\text{ rad}$ | $0.7305\text{ rad}$ | $2.6687\text{ px}$ | $\lambda / 5$ (CoG) \| $\lambda / 9$ (SpotNet) | Truncamiento en bordes (SpotNet +42%) |

---

## 3. Coeficientes Zernike Estimados (rad)

| Modo Noll | Inyectado (Teórico) | Húngaro (CoG) | Húngaro (SpotNet) | PatchNet (CoG) | PatchNet (SpotNet) | Fijo (SpotNet) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$Z_1$** | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ |
| **$Z_2$** | $0.0000$ | $+0.02$ | $-0.19$ | $-0.29$ | $-0.14$ | $-0.85$ |
| **$Z_3$** | $0.0000$ | $+0.01$ | $-0.14$ | $+0.03$ | $-0.30$ | $+0.30$ |
| **$Z_4$** | **$+11.3097$** | **$+11.32$** | **$+11.22$** | **$+11.12$** | **$+11.35$** | $+10.40$ (Subestimado) |
| **$Z_5$** | $0.0000$ | $+0.01$ | $-0.03$ | $-0.03$ | $-0.08$ | $+0.23$ |
| **$Z_6$** | **$-12.5664$** | **$-12.62$** | **$-12.75$** | **$-12.46$** | **$-12.77$** | $-11.91$ |
| **$Z_7$** | **$+9.4248$** | **$+9.47$** | **$+9.49$** | **$+9.30$** | **$+9.52$** | $+8.77$ (Subestimado) |
| **$Z_8$** | $0.0000$ | $-0.02$ | $+0.00$ | $+0.00$ | $+0.06$ | $+0.18$ |
| **$Z_9$** | $0.0000$ | $+0.00$ | $-0.03$ | $+0.04$ | $-0.05$ | $+0.35$ |
| **$Z_{10}$**| **$-7.5398$** | **$-7.56$** | **$-7.65$** | **$-7.42$** | **$-7.67$** | $-7.04$ (Subestimado) |

---

## 4. Análisis Técnico de los Resultados

1. **La importancia del Pre-tracking Dinámico confirmada:**
   - Sin pre-tracking (`--pretrack none`), la discrepancia sube a **$2.67\text{ px}$** y el RMSE se degrada hasta $1.26\text{ rad}$ (CoG). Los modos $Z_4, Z_7, Z_{10}$ se subestiman visiblemente por pérdida de luz en los bordes.
   - Con pre-tracking (tanto Húngaro como PatchNet), el error se desploma por debajo de **$0.20\text{ rad}$** (calidad sub-onda difractiva perfecta $\lambda/30$ a $\lambda/200$).

2. **Régimen Sin Colisión: El Algoritmo Húngaro alcanza precisión extrema:**
   - Cuando las subaperturas se deforman fuertemente pero no colisionan físicamente (separación preservada), la correlación con la plantilla del anillo ubica el píxel entero óptimo, logrando un RMSE asombroso de **$0.0304\text{ rad}$ ($\approx \lambda / 200$)**.

3. **PatchNet: Inferencia ultra-estable e independiente de la morfología:**
   - PatchNet mantiene una discrepancia media de apenas **$0.79\text{ px}$** y un RMSE de **$0.18 - 0.20\text{ rad}$ ($\lambda/32$)**, demostrando que entrega un centrado consistente sin depender de umbrales morfológicos.

