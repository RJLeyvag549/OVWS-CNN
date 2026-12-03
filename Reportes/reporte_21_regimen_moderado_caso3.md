# REPORTE 21: EVALUACIÓN EN RÉGIMEN MODERADO/BAJO (CASO 3): IMPACTO DEL PRE-TRACKING CON RUIDO CMOS REALISTA Y EFECTO SIN RUIDO

---

## 1. Parámetros de la Prueba Experimental

* **Modos de Zernike Inyectados (Noll):**
  * $Z_3$ (Tilt Vertical): $-0.80\,\lambda$ ($-5.0265\text{ rad}$)
  * $Z_4$ (Defocus): $+0.60\,\lambda$ ($+3.7699\text{ rad}$)
  * $Z_5$ (Astigmatismo Oblicuo): $-0.70\,\lambda$ ($-4.3982\text{ rad}$)
  * $Z_8$ (Coma Horizontal): $+0.90\,\lambda$ ($+5.6549\text{ rad}$)
* **Ruido CMOS:** Flujo $\Phi = 8 \times 10^6\text{ fot/s}$, $t_{\text{exp}} = 2.5\text{ s}$, $\eta = 0.7$, $\sigma_{\text{read}} = 25.0\,e^-$, $N_{\text{FWC}} = 30,000\,e^-$.
* **Modelo SpotNet:** `spotnet_model_v15.pth` (Parches de $128 \times 128\text{ px}$).

---

## 2. Resultados Comparativos de Calidad de Reconstrucción (CON RUIDO CMOS)

| Método de Pre-Tracking | RMSE CoG (rad) | RMSE SpotNet (rad) | Ganancia SpotNet vs CoG | Discrepancia CoG vs SpotNet | Calidad en Ondas ($\lambda$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PatchNet (CNN Global)** | $0.2617\text{ rad}$ | **0.1442 rad** | **+44.91% (Victoria Rotunda SpotNet)** | $0.4547\text{ px}$ | $\lambda / 43$ (SpotNet) |
| **Algoritmo Húngaro** | $0.2940\text{ rad}$ | **0.1827 rad** | **+37.87% (Victoria Rotunda SpotNet)** | $0.3837\text{ px}$ | $\lambda / 34$ (SpotNet) |
| **Sin Pre-Tracking (Fijo)**| $0.4144\text{ rad}$ | **0.2105 rad** | **+49.20% (Victoria Rotunda SpotNet)** | $1.4478\text{ px}$ | $\lambda / 30$ (SpotNet) |

---

## 3. Coeficientes Zernike Estimados (rad)

| Modo Noll | Inyectado (Teórico) | PatchNet (SpotNet) | Húngaro (SpotNet) | Fijo (SpotNet) | PatchNet (CoG) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$Z_1$** | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ |
| **$Z_2$** | $0.0000$ | $+0.27$ | $+0.34$ | $+0.35$ | $+0.52$ |
| **$Z_3$** | **$-5.0265$** | **$-5.08$** | **$-5.09$** | **$-5.08$** | **$-4.99$** |
| **$Z_4$** | **$+3.7699$** | **$+3.71$** | **$+3.75$** | **$+3.52$** | **$+3.79$** |
| **$Z_5$** | **$-4.3982$** | **$-4.40$** | **$-4.40$** | **$-4.38$** | **$-4.42$** |
| **$Z_6$** | $0.0000$ | $-0.08$ | $-0.12$ | $-0.12$ | $+0.01$ |
| **$Z_7$** | $0.0000$ | $+0.02$ | $+0.08$ | $-0.06$ | $+0.02$ |
| **$Z_8$** | **$+5.6549$** | **$+5.71$** | **$+5.68$** | **$+5.64$** | **$+5.73$** |
| **$Z_9$** | $0.0000$ | $+0.01$ | $+0.01$ | $+0.02$ | $-0.01$ |
| **$Z_{10}$**| $0.0000$ | $-0.05$ | $-0.02$ | $-0.07$ | $-0.03$ |

---

## 4. Conclusiones y Hallazgos Principales

1. **SpotNet supera a CoG en todos los métodos (+38% a +49%):**
   Bajo amplitudes moderadas con ruido CMOS realista, la red SpotNet demuestra su superioridad frente al centro de gravedad clásico, reduciendo el error a prácticamente la mitad en los tres casos.
2. **Victoria Absoluta de PatchNet:**
   La combinación **PatchNet + SpotNet** logró el récord de menor error de todo el experimento: **$0.1442\text{ rad}$ ($\approx \lambda / 43$)**, superando tanto al Algoritmo Húngaro ($0.1827\text{ rad}$) como a la referencia estática ($0.2105\text{ rad}$).
3. **Robustez ante el Ruido:**
   PatchNet centró las subaperturas con una discrepancia media de apenas **$0.45\text{ px}$** entre CoG y SpotNet, sin verse afectado por el ruido gaussiano de lectura del detector.

