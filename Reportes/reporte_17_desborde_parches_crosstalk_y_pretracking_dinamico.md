# REPORTE 17: DESAFÍO DE DESBORDE DE PARCHES (OUT-OF-BOUNDS) Y COLISIÓN ENTRE SUBAPERTURAS: JUSTIFICACIÓN DEL PRE-TRACKING DINÁMICO DE SPOTS EN OVWS

---

## 1. Contexto y Motivación Teórica

En los sensores de frente de onda de tipo Shack-Hartmann y en el Sensor de Frente de Onda de Vórtice Óptico (OVWS, $l=1$), la segmentación espacial de las subaperturas se realiza históricamente mediante **recortes fijos centrados en las posiciones de referencia no aberradas** (`ref_centroids`):
- **Algoritmo CoG Tradicional:** Ventana cuadrada fija de tamaño $(2 \cdot \text{win} + 1) = 161 \times 161\text{ px}$ (`win = 80 px`).
- **Red Neuronal SpotNet (v1 a v17):** Parche local cuadrado fijo de $128 \times 128\text{ px}$ ($\pm 64\text{ px}$ de semirango).
- **Separación Física entre Subaperturas Vecinas:** $\Delta_{\text{sep}} \approx 171\text{ px}$.

### El Límite de Rango Dinámico Fijo
Cuando el frente de onda sufre perturbaciones severas (amplitudes $> 1.5\lambda$ en modos de bajo orden y coma), el desplazamiento de la mancha supera el semiancho de captura ($> 64\text{ px}$ para SpotNet o $> 80\text{ px}$ para CoG). Esto desencadena dos fallos críticos en cascada:
1. **Truncamiento / Pérdida del Vórtice:** El anillo helicoidal toca el borde del parche o es expulsado por completo hacia la región no muestreada.
2. **Invasión Cruzada de Subapertura (*Spot Swapping / Crosstalk*):** La mancha de la subapertura $i$ invade el área de búsqueda de la subapertura contigua $j$. El detector asigna erróneamente esa posición a la subapertura vecina, quebrando la continuidad topológica de los gradientes de fase y colapsando la reconstrucción modal.

---

## 2. Protocolo Experimental: Inyección Modal Extrema de Colisión (2 Vórtices en un Solo Parche)

Se configuró en [`simulate_measurement_compare.py`](file:///c:/Users/rjley/OneDrive/Desktop/codes/codes-py/simulate_measurement_compare.py) una combinación modal extrema específicamente calculada para comprimir los frentes de onda y forzar que **dos anillos de vórtice terminen compartiendo simultáneamente el mismo parche de subapertura**:
- **Colisión 1:** El spot de la **Subapertura #2** viaja más de $100\text{ px}$ hacia arriba e invade el **Parche #5** (compartiéndolo con el spot #5).
- **Colisión 2:** El spot de la **Subapertura #3** viaja hacia arriba e invade el **Parche #6** (compartiéndolo con el spot #6).

| Modo de Zernike (Noll) | Amplitud Inyectada ($\lambda$) | Amplitud en Fase Radianes ($2\pi \cdot a_k$) |
|---|:---:|:---:|
| **$Z_3$ (Tilt Y)** | $-3.50\,\lambda$ | $-21.9911\text{ rad}$ |
| **$Z_6$ (Astigmatismo Vertical)** | $+2.50\,\lambda$ | $+15.7080\text{ rad}$ |
| **$Z_8$ (Coma Horizontal)** | $+3.50\,\lambda$ | $+21.9911\text{ rad}$ |

---

## 3. Resultados Experimentales: Ruptura de Concordancia y Discrepancias Masivas

Bajo este estrés de colisión y deformación cúbica extrema, las discrepancias entre el algoritmo clásico CoG y la red neuronal SpotNet alcanzan niveles sin precedentes en todo el proyecto:

```text
================================================================================
             EVALUACIÓN DE EXACTITUD Y CONCORDANCIA POR SUBAPERTURA
================================================================================
SubAp    | Desplaz. CoG (px)  | Desplaz. SpotNet (px)  | Discrepancia (px)  | Concordancia
--------------------------------------------------------------------------------
SubAp 1  | 57.0419            | 44.9395                | 12.1645            | Subpíxel (<0.30 px)
SubAp 2  | 60.2119            | 44.4538                | 15.9137            | Subpíxel (<0.30 px)
SubAp 3  | 76.6770            | 32.5391                | 44.4698            | Subpíxel (<0.30 px) [COLAPSO TOTAL]
SubAp 4  | 4.6602             | 27.4531                | 26.4738            | Subpíxel (<0.30 px)
SubAp 5  | 10.1531            | 35.2066                | 25.2444            | Subpíxel (<0.30 px) [2 VÓRTICES: #2 y #5]
SubAp 6  | 13.8499            | 36.3309                | 22.6097            | Subpíxel (<0.30 px) [2 VÓRTICES: #3 y #6]
SubAp 7  | 41.1574            | 51.2315                | 10.9949            | Subpíxel (<0.30 px)
SubAp 8  | 44.4890            | 32.6511                | 12.2865            | Subpíxel (<0.30 px)
SubAp 9  | 51.3755            | 50.1258                | 1.7132             | Subpíxel (<0.30 px)
SubAp 10 | 50.8472            | 50.3106                | 1.4359             | Subpíxel (<0.30 px)
SubAp 11 | 38.2370            | 40.7971                | 2.6776             | Subpíxel (<0.30 px)
SubAp 12 | 3.7322             | 4.6781                 | 3.2289             | Subpíxel (<0.30 px)
SubAp 13 | 58.3958            | 40.8427                | 17.6601            | Subpíxel (<0.30 px)
SubAp 14 | 53.9559            | 59.0765                | 5.1847             | Subpíxel (<0.30 px)
SubAp 15 | 32.4285            | 36.4704                | 4.0427             | Subpíxel (<0.30 px)
SubAp 16 | 29.9325            | 38.2755                | 8.5271             | Subpíxel (<0.30 px)
SubAp 17 | 66.6789            | 39.5696                | 27.1197            | Subpíxel (<0.30 px)
SubAp 18 | 41.3439            | 59.3911                | 18.0515            | Subpíxel (<0.30 px)
SubAp 19 | 47.9597            | 61.4782                | 13.5547            | Subpíxel (<0.30 px)
================================================================================
Discrepancia Euclidiana Promedio (CoG vs spotnet_model_v15): 14.3870 px
Discrepancia Máxima:                                    44.4698 px (SubAp 3)
Desviación Estándar de la Discrepancia:                 10.9128 px
================================================================================
```

---

## 4. Reconstrucción Modal y Análisis del Colapso

### Coeficientes Estimados de Zernike (rad):
| Modo Noll | Inyectado (Teórico) | CoG Tradicional | SpotNet-v15 | Error Absoluto CoG | Error Absoluto SpotNet |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$Z_1$ (Piston)** | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ |
| **$Z_2$ (Tip X)** | $0.0000$ | $-3.6625$ | $-6.3448$ | $3.6625$ | $6.3448$ |
| **$Z_3$ (Tilt Y)** | **$-21.9911$** | $-15.3959$ | $-14.7245$ | $6.5952$ | $7.2666$ |
| **$Z_4$ (Defocus)** | $0.0000$ | $1.3596$ | $1.0326$ | $1.3596$ | $1.0326$ |
| **$Z_5$ (Astig. Obl)** | $0.0000$ | $0.7375$ | $2.0839$ | $0.7375$ | $2.0839$ |
| **$Z_6$ (Astig. Vert)**| **$+15.7080$** | $9.0757$ | $6.2739$ | $6.6323$ | $9.4341$ |
| **$Z_7$ (Coma Vert)** | $0.0000$ | $1.9046$ | $1.1155$ | $1.9046$ | $1.1155$ |
| **$Z_8$ (Coma Horiz)**| **$+21.9911$** | $15.3938$ | $13.6113$ | $6.5973$ | $8.3798$ |
| **$Z_9$ (Trébol Obl)** | $0.0000$ | $0.0230$ | $2.3302$ | $0.0230$ | $2.3302$ |
| **$Z_{10}$ (Trébol Vert)**| $0.0000$ | $0.7065$ | $-1.7132$ | $0.7065$ | $1.7132$ |

### Calidad Global de Reconstrucción de Frente de Onda:
* **RMSE Fase Reconstruida (CoG):** **$5.2811\text{ rad}$ ($0.8405\,\lambda$)**
* **RMSE Fase Reconstruida (SpotNet-v15):** **$7.0345\text{ rad}$ ($1.1196\,\lambda$)**
* **Reducción de error SpotNet vs CoG:** **$-33.20\%$ (Degradación mutua)**

---

## 5. Diagnóstico Físico: El Fenómeno de 2 Vórtices en una Misma Ventana

### A. Subaperturas de Colisión (#5 y #6)
1. **En el Parche #5 (Discrepancia de $25.24\text{ px}$):**
   - El anillo propio de la SubAp 5 apenas se desplazó $\sim 10\text{ px}$ de su centro.
   - Sin embargo, el anillo de la SubAp 2 subió violentamente y se estacionó dentro del parche 5.
   - **Comportamiento de CoG:** CoG promedió la intensidad de **ambas manchas a la vez**, calculando un centroide ficticio en el punto medio entre los dos vórtices ($10.15\text{ px}$).
   - **Comportamiento de SpotNet:** La red convolucional se encontró con una imagen totalmente fuera de distribución (OOD: dos agujeros negros en el mismo parche cuando fue entrenada con uno solo). La red predijo $35.20\text{ px}$, generando una discrepancia de más de $25\text{ px}$.
2. **En el Parche #6 (Discrepancia de $22.61\text{ px}$):**
   - El spot de la SubAp 3 invadió la ventana de la SubAp 6, duplicando el error de asignación.

### B. Subapertura 3 (Discrepancia Extrema de $44.47\text{ px}$):
- CoG reportó $76.67\text{ px}$ de desplazamiento (captando el lóbulo en el extremo del parche de $160\text{ px}$).
- SpotNet reportó solo $32.53\text{ px}$ porque el vórtice ya se había fugado del parche de $128\text{ px}$, dejando la ventana prácticamente vacía.

### C. Alucinación de Modos Espurios
Debido a la confusión de qué mancha pertenece a qué subapertura:
- Se generaron modos espurios que **no existían en la inyección real**:
  - $Z_2$ (Tip X inyectado $= 0.00\text{ rad}$) $\rightarrow$ Reconstruido en $-3.66\text{ rad}$ (CoG) y $-6.34\text{ rad}$ (SpotNet).
  - $Z_5$ (Astigmatismo oblicuo inyectado $= 0.00\text{ rad}$) $\rightarrow$ Reconstruido en $+2.08\text{ rad}$.
  - $Z_9$ (Trébol inyectado $= 0.00\text{ rad}$) $\rightarrow$ Reconstruido en $+2.33\text{ rad}$.
- Esto demuestra que cuando los spots colisionan entre ventanas, la matriz de reconstrucción modal de Zernike proyecta los errores geométricos sobre modos espurios de orden superior.

---

## 6. Conclusión y Justificación para la Tesis / Trabajo Futuro

Este experimento constituye la **prueba de concepto definitiva** de que:
1. Ninguna red neuronal convolucional basada en ventanas fijas puede resolver el problema de la invasión cruzada (*crosstalk*) si dos vórtices entran en el mismo parche.
2. Se justifica formalmente la propuesta del profesor: **implementar un algoritmo de Pre-Tracking y Detección Global Previa (Hungarian Algorithm o Detección de Objetos / Voronoi Dinámico)** antes de la inferencia, garantizando que cada vórtice tenga asignado su número de subapertura unívoco sin importar la severidad de la turbulencia.
