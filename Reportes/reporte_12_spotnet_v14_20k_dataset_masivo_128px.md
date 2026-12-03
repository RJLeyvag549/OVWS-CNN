# Reporte de Entrenamiento y Benchmark: SpotNet-v14 (128x128 px, 5C, Dataset Masivo 20k)

**Fecha:** 2026-10-14  
**Modelo Guardado:** `spotnet_model_v14.pth`  
**Arquitectura:** `SpotNet5C` (5 Bloques Convolucionales + CoordConv Cartesiano + Cabeza Densa)  
**Resolución de Parche:** $128 \times 128\text{ px}$  
**Dataset:** `dataset_patches_128_20k.npz` (20.000 frentes de onda = 380.000 parches totales)  
* **Entrenamiento (80%):** 304.000 parches  
* **Validación (10%):** 38.000 parches  
* **Prueba (10%):** 38.000 parches  
* **Supervisión Ground Truth:** Derivadas analíticas cartesianas exactas ($A_{\text{cart}}$ sin singularidad en $r=0$).  

---

## 1. Registro Completo de Épocas de Entrenamiento (30 Épocas)

* **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA)
* **Tiempo Total de Entrenamiento:** 191.38 minutos (~3.19 horas)
* **Tamaño de Lote (`batch_size`):** 128
* **Optimizador:** `AdamW(lr=1e-4, weight_decay=1e-4)`
* **Scheduler:** Warmup lineal (3 épocas) + `CosineAnnealingLR(T_max=27, eta_min=1e-6)`
* **Función de Pérdida:** `SmoothL1Loss(beta=1.0)`

| Época | Learning Rate (LR) | Train Loss | Val Loss | Error Estimado (px) | Estado / Checkpoint |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | 0.000010 | 20.484827 | 3.294385 | 3.7944 px | [Guardado Mejor Modelo] |
| **02** | 0.000040 | 2.009633 | 0.144896 | 0.5383 px | [Guardado Mejor Modelo] |
| **03** | 0.000070 | 1.560972 | 0.535840 | 1.0358 px | - |
| **04** | 0.000100 | 1.343781 | 0.815482 | 1.3155 px | - |
| **05** | 0.000100 | 1.279088 | 0.243949 | 0.6985 px | - |
| **06** | 0.000099 | 1.262674 | 0.311088 | 0.7888 px | - |
| **07** | 0.000097 | 1.249530 | 0.096121 | 0.4385 px | [Guardado Mejor Modelo] |
| **08** | 0.000095 | 1.236029 | 0.527453 | 1.0275 px | - |
| **09** | 0.000092 | 1.230542 | 0.110213 | 0.4695 px | - |
| **10** | 0.000088 | 1.230142 | 0.065603 | 0.3622 px | [Guardado Mejor Modelo] |
| **11** | 0.000084 | 1.221010 | 0.180188 | 0.6003 px | - |
| **12** | 0.000080 | 1.217310 | 0.254409 | 0.7133 px | - |
| **13** | 0.000075 | 1.211050 | 0.113077 | 0.4756 px | - |
| **14** | 0.000070 | 1.214013 | 0.117168 | 0.4841 px | - |
| **15** | 0.000065 | 1.208093 | 0.302538 | 0.7779 px | - |
| **16** | 0.000059 | 1.204698 | 0.033913 | 0.2604 px | [Guardado Mejor Modelo] |
| **17** | 0.000053 | 1.205623 | 0.687673 | 1.1877 px | - |
| **18** | 0.000048 | 1.200835 | 0.062659 | 0.3540 px | - |
| **19** | 0.000042 | 1.197467 | 0.034386 | 0.2622 px | - |
| **20** | 0.000036 | 1.195070 | 0.507477 | 1.0075 px | - |
| **21** | 0.000031 | 1.194192 | 0.051011 | 0.3194 px | - |
| **22** | 0.000026 | 1.193675 | 0.034422 | 0.2624 px | - |
| **23** | 0.000021 | 1.193332 | 0.039929 | 0.2826 px | - |
| **24** | 0.000017 | 1.188424 | 0.046801 | 0.3059 px | - |
| **25** | **0.000013** | **1.191015** | **0.022695** | **0.2130 px** | **[MEJOR MODELO GUARDADO]** |
| **26** | 0.000009 | 1.185494 | 0.042055 | 0.2900 px | - |
| **27** | 0.000006 | 1.186411 | 0.041875 | 0.2894 px | - |
| **28** | 0.000004 | 1.185816 | 0.025894 | 0.2276 px | - |
| **29** | 0.000002 | 1.181303 | 0.035948 | 0.2681 px | - |
| **30** | 0.000001 | 1.181204 | 0.033145 | 0.2575 px | - |

> **Hito del Checkpoint:** El mejor punto de convergencia generalizado se obtuvo en la **Época 25** con `Val Loss = 0.022695` y un error medio cuadrático en validación de solo **$0.2130\text{ px}$** sobre 38.000 parches no vistos.

---

## 2. Evaluación de Inferencia y Reconstrucción: CoG vs SpotNet-v14

Evaluación bajo una inyección sintética severa de 9 modos de Zernike simultáneos en la pupila ($R_{\text{norm}} = 1.0$), generando desplazamientos continuos de hasta $\sim 24\text{ px}$.

### A. Coeficientes Zernike Estimados vs Inyectados

| Modo Noll | Denominación | Inyectado ($\lambda$) | Inyectado Teórico (rad) | CoG Tradicional (rad) | SpotNet-v14 CNN (rad) | Error CoG | Error SpotNet | Ganancia SpotNet |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$Z_1$** | Pistón | $0.00\lambda$ | $0.0000$ | $0.0000$ | $0.0000$ | $0.0000\text{ rad}$ | $0.0000\text{ rad}$ | Invariante |
| **$Z_2$** | Tilt Y | $+0.70\lambda$ | **$+4.3982$** | $+3.8621$ | **$+4.1335$** | $0.5361\text{ rad}$ | **$0.2647\text{ rad}$** | **$50.6\%$ mejor** |
| **$Z_3$** | Tip X | $-0.60\lambda$ | **$-3.7699$** | $-3.3485$ | **$-3.6900$** | $0.4214\text{ rad}$ | **$0.0799\text{ rad}$** | **$81.0\%$ mejor** |
| **$Z_4$** | Astig. Oblicuo | $+0.50\lambda$ | **$+3.1416$** | $+2.9551$ | **$+3.0896$** | $0.1865\text{ rad}$ | **$0.0520\text{ rad}$** | **$72.1\%$ mejor** |
| **$Z_5$** | Desenfogue | $+0.45\lambda$ | **$+2.8274$** | $+2.6444$ | **$+2.8073$** | $0.1830\text{ rad}$ | **$0.0201\text{ rad}$** | **$89.0\%$ mejor** |
| **$Z_6$** | Astig. Vertical | $-0.40\lambda$ | **$-2.5133$** | $-2.2936$ | **$-2.4591$** | $0.2197\text{ rad}$ | **$0.0542\text{ rad}$** | **$75.3\%$ mejor** |
| **$Z_7$** | Trefoil Y | $+0.35\lambda$ | **$+2.1991$** | $+2.0889$ | **$+2.1437$** | $0.1102\text{ rad}$ | **$0.0554\text{ rad}$** | **$49.7\%$ mejor** |
| **$Z_8$** | Coma Y | $-0.30\lambda$ | **$-1.8850$** | $-1.8013$ | **$-1.8408$** | $0.0837\text{ rad}$ | **$0.0442\text{ rad}$** | **$47.2\%$ mejor** |
| **$Z_9$** | Coma X | $+0.25\lambda$ | **$+1.5708$** | $+1.4590$ | **$+1.5701$** | $0.1118\text{ rad}$ | **$0.0007\text{ rad}$** | **Exacto ($99.4\%$ mejor)** |
| **$Z_{10}$** | Trefoil X | $-0.20\lambda$ | **$-1.2566$** | $-1.1526$ | **$-1.2174$** | $0.1040\text{ rad}$ | **$0.0392\text{ rad}$** | **$62.3\%$ mejor** |

### B. Métrica Global de Calidad del Frente de Onda (RMSE Fase)

$$\text{RMSE}_{\text{CoG}} = 0.0480\text{ rad} \qquad \longrightarrow \qquad \mathbf{\text{RMSE}_{\text{SpotNet-v14}} = 0.0320\text{ rad}}$$

> **Impacto Principal:** SpotNet-v14 reduce el error RMS global de reconstrucción de fase en un **$33.3\%$** respecto al algoritmo tradicional CoG.

---

## 3. Análisis Físico de las Discrepancias Subpíxel

* **Discrepancia Euclidiana Promedio (CoG vs SpotNet):** $0.7796\text{ px}$
* **Discrepancia Máxima:** $1.8043\text{ px}$ (Subapertura 16)
* **Desviación Estándar:** $0.4146\text{ px}$

### ¿Por qué CoG subestima sistemáticamente las amplitudes?
1. **Atenuación por lóbulo de intensidad en vórtices:** En presencia de aberraciones combinadas (especialmente Tip/Tilt, Coma y Astigmatismo), el anillo del vórtice se deforma y concentra el brillo en un lóbulo lateral. CoG calcula el centro de masa ponderado por intensidad, lo que 'arrastra' el centroide hacia el lóbulo brillante en lugar de seguir el centro topológico del vórtice óptico.
2. **Corrección de SpotNet:** La red neuronal fue entrenada contra las derivadas analíticas cartesianas puras ($A_{\text{cart}}$). Por tanto, no mide masa de fotones, sino que predice la verdadera singularidad de fase. Por esa razón:
   * En $Z_5$ (desenfogue) el error cae a casi cero ($2.8073$ frente a $2.8274$ rad teóricos).
   * En $Z_9$ (coma) la reconstrucción es casi matemáticamente perfecta: $1.5701$ frente a $1.5708$ rad (error $< 0.05\%$).
   * En todas las subaperturas periféricas con grandes desplazamientos ($> 20\text{ px}$ como SubAp 2, 3, 16 y 19), SpotNet mide desplazamientos mayores que CoG, compensando el sesgo de compresión intrínseco de CoG.

---

## 4. Análisis de Complejidad Asintótica y Benchmark de Velocidad (CPU vs GPU)

Se realizó un análisis de complejidad algorítmica y una medición empírica de tiempo de respuesta puro (sin incluir renderizado gráfico ni I/O de disco) dentro de `simulate_measurement_compare.py`.

### A. Complejidad Asintótica Formal (Big-O)

Considerando una ventana de parche cuadrada de dimensión lineal $n \times n$ píxeles ($n = 128$) y $K = 19$ subaperturas fijas:

* **Centro de Gravedad (CoG):**
  * **Complejidad Temporal:** $\mathcal{O}(n^2)$. Suma e integra momentos lineales de primer orden sobre los $n^2$ píxeles del parche.
  * **Complejidad Espacial:** $\mathcal{O}(n^2)$. Mantiene en memoria auxiliar únicamente las matrices temporales del parche y las cuadrículas de coordenadas.
  * **Constante Oculta:** Mínima (alrededor de 5 operaciones primitivas FLOPs por píxel).

* **SpotNet-5C (CNN):**
  * **Complejidad Temporal:** $\mathcal{O}(n^2)$. Los 5 bloques convolucionales reducen progresivamente la resolución espacial mediante submuestreo por MaxPool ($n \to n/2 \to n/4 \to \dots$), mientras que la capa `AdaptiveAvgPool2d((4, 4))` y la cabeza densa final desacoplan el regresor a un costo constante $\mathcal{O}(1)$.
  * **Complejidad Espacial:** $\mathcal{O}(n^2)$. Dominada por los mapas de activación de la primera capa convolucional.
  * **Constante Oculta:** Elevada (~1.500 a 3.000 operaciones por píxel debido a los bancos de filtros convolucionales 2D con hasta 128 canales).

> **Conclusión Teórica:** Ambos métodos comparten exactamente el mismo orden de crecimiento asintótico $\mathcal{O}(n^2)$, pero difieren radicalmente en la constante multiplicativa de operaciones por píxel.

---

### B. Medición Experimental de Tiempo de Inferencia (20 Iteraciones, Warm-up Sincronizado)

* **Entorno de Hardware:**
  * **Procesador (CPU):** Multihilo (NumPy y PyTorch CPU).
  * **Tarjeta Gráfica (GPU):** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA con `torch.cuda.synchronize()`).
* **Muestreo:** 19 subaperturas simultáneas en parches nativos de $128 \times 128\text{ px}$.

| Algoritmo | Plataforma de Cómputo | Tiempo de Respuesta (ms) | Rendimiento (FPS) | Relación de Velocidad |
| :--- | :---: | :---: | :---: | :---: |
| **CoG Tradicional** | **CPU** | **$2.183\text{ ms}$** | **$458.0\text{ FPS}$** | **$23.50\times$ más rápido que CNN en CPU** |
| **SpotNet-v14 (CNN)** | **CPU (Sin GPU)** | **$51.299\text{ ms}$** | **$19.5\text{ FPS}$** | Base en CPU pura |
| **SpotNet-v14 (CNN)** | **GPU (CUDA)** | **$7.118\text{ ms}$** | **$140.5\text{ FPS}$** | **$7.21\times$ aceleración por hardware** |

---

### C. Conclusiones y Discusión Crítica

1. **Comparativa en igualdad de condiciones (CPU pura): CoG es $23.5\times$ más rápido que la CNN:**  
   Al ejecutar ambos métodos estrictamente sobre el procesador central (CPU), CoG procesa los 19 parches en apenas **$2.183\text{ ms}$** (~$458.0\text{ FPS}$), mientras que la CNN SpotNet-5C requiere **$51.299\text{ ms}$** (~$19.5\text{ FPS}$). Esto demuestra de manera contundente la disparidad en la **constante oculta**: aunque ambas formulaciones comparten la complejidad asintótica $\mathcal{O}(n^2)$, las 5 capas convolucionales con hasta 128 canales demandan cientos de millones de FLOPs más que el promedio ponderado de CoG. En CPU pura, la CNN no alcanza la tasa de refresco mínima recomendada para control en tiempo real en lazo cerrado (>30 Hz).
2. **Aceleración indispensable por GPU:**  
   Al activar la GPU NVIDIA RTX 3050, el paralelismo masivo de CUDA reduce el tiempo de inferencia de **$51.30\text{ ms}$ a $7.12\text{ ms}$** (una aceleración de **$7.2\times$**), alcanzando **$140.5\text{ FPS}$** y garantizando plena viabilidad para operar en lazo cerrado.
3. **Comparativa cruzada (CoG CPU vs SpotNet GPU):**  
   Aun contando con aceleración por GPU, **la CNN tarda más del triple de tiempo ($3.26\times$) que CoG ejecutándose en la CPU** ($7.118\text{ ms}$ vs $2.183\text{ ms}$). Esto evidencia el costo intrínseco de procesamiento de una red neuronal frente a un estimador de cálculo directo.
4. **La Justificación Física del Costo Computacional:**  
   Los $\sim 5\text{ ms}$ adicionales requeridos por la GPU se traducen en un beneficio físico determinante:
   * **Reducción del $33.3\%$** en el error RMS global de fase reconstruida ($0.0320\text{ rad}$ vs $0.0480\text{ rad}$).
   * **Inmunidad al sesgo por intensidad:** SpotNet localiza la singularidad topológica pura en el centro del vórtice, mientras que CoG es arrastrado hasta $1.80\text{ px}$ por los lóbulos brillantes del anillo en aberraciones severas.

---

## 5. Archivos Generados
* `comparacion_desplazamientos_cog_vs_spotnet.png`: Vectores de gradiente en el plano del sensor.
* `comparacion_reconstruccion_cog_vs_spotnet.png`: Comparativa de mapas de fase 2D y perfiles de error residual.
* `comparacion_parches_roi_parte1.png`: Parches 1 a 10 con marcadores de referencia, Ground Truth analítico, CoG y SpotNet.
* `comparacion_parches_roi_parte2.png`: Parches 11 a 19.

