# REPORTE 18: COMPARATIVA DE PRE-TRACKING DINÁMICO EN OVWS (l=1): PATCHNET (CNN GLOBAL) VS ALGORITMO HÚNGARO (MORFOLÓGICO) VS REFERENCIA FIJA

---

## 1. Contexto y Objetivos del Experimento

En el Sensor de Frente de Onda de Vórtice Óptico (OVWS, $l=1$), la detección y centrado de los 19 parches locales bajo turbulencia severa es el cuello de botella más crítico.
Cuando las aberraciones provocan desplazamientos grandes o colisiones entre subaperturas adyacentes ($\Delta_{\text{sep}} \approx 171\text{ px}$):
1. **Sin Pre-tracking (`--pretrack none`):** Los parches estáticos centrados en `ref_centroids` truncan los vórtices o sufren invasión cruzada (*crosstalk*).
2. **Pre-tracking Clásico Húngaro (`--pretrack hungarian`):** Filtra morfológicamente el anillo de luz y el núcleo oscuro, y resuelve la asignación biyectiva mediante el Algoritmo Húngaro (`scipy.optimize.linear_sum_assignment`).
3. **Pre-tracking Propuesto PatchNet (`--pretrack patchnet`):** Red Neuronal Convolucional profunda de 6 etapas con canales **CoordConv** entrenada sobre 6,000 frentes de onda con estadística de Kolmogorov y ruido CMOS realista para predecir simultáneamente el vector global de desplazamientos $(\Delta y, \Delta x)_{1..19}$.

---

## 2. Protocolo de Prueba Experimental

* **Aberración Inyectada (Caso Extremo de Colisión - Reporte 17):**
  * $Z_3$ (Tilt Vertical): $-3.50\,\lambda$ ($-21.9911\text{ rad}$)
  * $Z_6$ (Astigmatismo Vertical): $+2.50\,\lambda$ ($+15.7080\text{ rad}$)
  * $Z_8$ (Coma Horizontal): $+3.50\,\lambda$ ($+21.9911\text{ rad}$)
* **Ruido CMOS:** Flujo $\Phi = 8 \times 10^6\text{ fot/s}$, $t_{\text{exp}} = 2.5\text{ s}$, $\eta = 0.7$, $\sigma_{\text{read}} = 25.0\,e^-$, $N_{\text{FWC}} = 30,000\,e^-$.
* **Modelo SpotNet Evaluado:** `spotnet_model_v15.pth` (Parches $128 \times 128\text{ px}$).

---

## 3. Resultados Comparativos de Calidad de Reconstrucción

| Método de Pre-Tracking | RMSE CoG (rad) | RMSE SpotNet (rad) | Ganancia SpotNet vs CoG | Desplazamiento Máx. Detectado | Estado Topológico |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PatchNet (CNN Global)** | **2.8728 rad** ($0.4572\,\lambda$) | **2.7469 rad** ($0.4372\,\lambda$) | **+4.38% (Supera a CoG)** | $44.85\text{ px}$ | **Preservado (Sin saltos erróneos)** |
| **Sin Pre-Tracking (Fijo)**| $6.1127\text{ rad}$ ($0.9729\,\lambda$) | $7.3357\text{ rad}$ ($1.1675\,\lambda$) | $-20.01\%$ | N/A (Parches fijos) | Pérdida parcial de spot / Truncado |
| **Algoritmo Húngaro** | $16.7083\text{ rad}$ ($2.6592\,\lambda$) | $16.0245\text{ rad}$ ($2.5504\,\lambda$) | $+4.09\%$ | $223.74\text{ px}$ | **Colapso por Spot Swapping (~200 px)** |

---

## 4. Reconstrucción Modal de Zernike Estimada (rad)

| Modo Noll | Inyectado (Teórico) | PatchNet (CoG) | PatchNet (SpotNet) | Húngaro (SpotNet) | Sin Pretrack (SpotNet) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$Z_1$** | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ |
| **$Z_2$** | $0.0000$ | $-2.18$ | **$-3.65$** | $+28.88$ (Espurio masivo) | $-6.44$ |
| **$Z_3$** | **$-21.9911$** | $-19.34$ | **$-22.85$ (Muy cercano)** | $-28.04$ | $-14.31$ (Subestimado) |
| **$Z_4$** | $0.0000$ | $+0.74$ | **$-0.22$** | $-12.23$ (Espurio) | $+1.07$ |
| **$Z_5$** | $0.0000$ | $+1.10$ | **$+2.14$** | $+2.43$ | $+1.94$ |
| **$Z_6$** | **$+15.7080$** | $+12.99$ | **$+12.44$** | $+14.13$ | $+6.02$ (Colapso) |
| **$Z_7$** | $0.0000$ | $+2.20$ | **$+0.93$** | $-1.15$ | $+1.15$ |
| **$Z_8$** | **$+21.9911$** | $+17.10$ | **$+20.45$ (Muy cercano)** | $+20.53$ | $+12.84$ (Colapso) |
| **$Z_9$** | $0.0000$ | $-0.17$ | **$+0.53$** | $-1.12$ | $+2.43$ |
| **$Z_{10}$**| $0.0000$ | $-0.42$ | **$-1.56$** | $+9.61$ (Espurio) | $-1.91$ |

---

## 5. Análisis Técnico y Conclusiones Fundamentales

### 1. El colapso del Algoritmo Húngaro (RMSE = 16.02 rad)
El algoritmo morfológico busca máximos locales de correlación con la plantilla de anillo. Bajo este caso extremo de coma y astigmatismo, el spot de la subapertura #2 invadió físicamente la celda de la #5, y el #3 invadió la #6. Al fusionarse o solaparse dos coronas, el detector de picos detectó manchas cruzadas. El algoritmo de asignación bipartita se vio forzado a emparejar subaperturas lejanas (SubAp 1, 9, 13 y 17) con spots a **más de 200 píxeles de distancia** (mayor que el paso del retículo $\approx 171\text{ px}$). Esto introdujo gradientes espurios de alta frecuencia que destruyeron la reconstrucción modal, alucinando $Z_2 \approx 29\text{ rad}$ y $Z_4 \approx -12\text{ rad}$.

### 2. El comportamiento de la Referencia Fija (`--pretrack none`, RMSE = 7.33 rad)
Sin pre-tracking, los parches no se mueven. Esto evita los saltos catastróficos de 200 px, pero al salirse los spots fuera de los parches de $128\text{ px}$, la red SpotNet sufre truncamiento severo: el modo $Z_3$ queda subestimado en $-14.31\text{ rad}$ (frente a $-21.99\text{ rad}$) y $Z_6$ cae a $6.02\text{ rad}$ (frente a $15.71\text{ rad}$). SpotNet pierde un **20%** de precisión frente a CoG por la falta de información visual en el parche.

### 3. El Triunfo de PatchNet (RMSE = 2.74 rad)
* **PatchNet no busca máximos locales independientes**: gracias a sus canales **CoordConv** y sus 6 etapas convolucionales que cubren todo el plano receptor (512×512 px), comprende la estructura hexagonal completa del sensor.
* No sufre *Spot Swapping*: limitó el desplazamiento dinámico a un rango físicamente coherente ($25.21\text{ px}$ promedio, $44.85\text{ px}$ máximo).
* Centró perfectamente los 19 parches locales, permitiendo que **SpotNet superara a CoG en un +4.38%** y redujera el error de frente de onda a menos de la mitad del caso estático ($2.74\text{ rad}$ vs $7.33\text{ rad}$).

