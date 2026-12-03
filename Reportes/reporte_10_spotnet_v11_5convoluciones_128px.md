# Reporte de Entrenamiento y Benchmark: SpotNet-v11 (128x128 px, 5C)

**Fecha:** 2026-10-06  
**Modelo:** `spotnet_model_v11.pth`  
**Arquitectura:** `SpotNet5C` (5 Bloques Convolucionales + CoordConv + Cabeza Densa)  
**Resolución de Parche:** $128 \times 128$ px  
**Dataset:** `dataset_patches_128_10k.npz` (10.000 muestras totales = 190.000 parches)  
* **Entrenamiento (80%):** 152.000 parches
* **Validación (10%):** 19.000 parches
* **Prueba (10%):** 19.000 parches
* **Rango de Turbulencia:** $\text{Turb} \in [0.10, 4.00]$

---

## 1. Registro Completo de Épocas de Entrenamiento (30 Épocas)

* **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA)
* **Tiempo Total de Entrenamiento:** 66.26 minutos (~2.2 min / época)
* **Optimizador:** `AdamW(lr=1e-4)`
* **Scheduler:** `CosineAnnealingLR(T_max=30, eta_min=1e-6)`
* **Función de Pérdida:** `SmoothL1Loss(beta=1.0)`
* **Tamaño de Lote (`batch_size`):** 64

| Época | Learning Rate (LR) | Train Loss | Val Loss | Error Estimado (px) | Estado / Checkpoint |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | 0.000100 | 4.062921 | 0.273602 | 0.7397 px | [Guardado Mejor Modelo] |
| **02** | 0.000100 | 1.339182 | 0.417494 | 0.9138 px | - |
| **03** | 0.000099 | 1.240501 | 0.178988 | 0.5983 px | [Guardado Mejor Modelo] |
| **04** | 0.000098 | 1.216244 | 0.169466 | 0.5822 px | [Guardado Mejor Modelo] |
| **05** | 0.000096 | 1.208001 | 0.228745 | 0.6764 px | - |
| **06** | 0.000093 | 1.193806 | 0.067009 | 0.3661 px | [Guardado Mejor Modelo] |
| **07** | 0.000091 | 1.193595 | 0.035040 | 0.2647 px | [Guardado Mejor Modelo] |
| **08** | 0.000087 | 1.178262 | 0.044437 | 0.2981 px | - |
| **09** | 0.000084 | 1.177455 | 0.703166 | 1.2032 px | Pico transitorio |
| **10** | 0.000080 | 1.179170 | 0.097094 | 0.4407 px | - |
| **11** | 0.000075 | 1.179360 | 0.039443 | 0.2809 px | - |
| **12** | 0.000071 | 1.175125 | 0.192374 | 0.6203 px | - |
| **13** | 0.000066 | 1.169896 | 0.265381 | 0.7285 px | - |
| **14** | 0.000061 | 1.166642 | 0.132326 | 0.5144 px | - |
| **15** | 0.000056 | 1.168791 | 0.029636 | 0.2435 px | [Guardado Mejor Modelo] |
| **16** | 0.000051 | 1.160264 | 0.029178 | 0.2416 px | [Guardado Mejor Modelo] |
| **17** | 0.000045 | 1.160464 | 0.060297 | 0.3473 px | - |
| **18** | 0.000040 | 1.161712 | 0.050796 | 0.3187 px | - |
| **19** | 0.000035 | 1.157462 | 0.015968 | 0.1787 px | [Guardado Mejor Modelo] |
| **20** | 0.000030 | 1.155458 | 0.097656 | 0.4419 px | - |
| **21** | 0.000026 | 1.158079 | 0.024112 | 0.2196 px | - |
| **22** | 0.000021 | 1.148256 | 0.093480 | 0.4324 px | - |
| **23** | 0.000017 | 1.150242 | 0.037330 | 0.2732 px | - |
| **24** | 0.000014 | 1.155942 | 0.015734 | 0.1774 px | [Guardado Mejor Modelo] |
| **25** | 0.000010 | 1.148198 | 0.025746 | 0.2269 px | - |
| **26** | 0.000008 | 1.149723 | 0.034807 | 0.2638 px | - |
| **27** | 0.000005 | 1.150702 | 0.027364 | 0.2339 px | - |
| **28** | 0.000003 | 1.147001 | 0.020666 | 0.2033 px | - |
| **29** | **0.000002** | **1.150468** | **0.009841** | **0.1403 px** | **[MEJOR MODELO GUARDADO]** |
| **30** | 0.000001 | 1.141721 | 0.018909 | 0.1945 px | - |

> **Nota Clave:** El mejor modelo retenido corresponde a la **Época 29** con un error de validación de **$0.1403\text{ px}$ (precisión subpíxel récord)**.

---

## 2. Evaluación Comparativa de Inferencia (SpotNet-v11 vs CoG)

**Condición de Prueba:** Inyección severa de Zernike ($Z_1 = 0.3\lambda, Z_5 = 1.5\lambda, Z_6 = 0.8\lambda$).

### A. Desplazamientos y Discrepancias por Subapertura
* **Discrepancia Euclidiana Promedio (CoG vs SpotNet):** $0.3483\text{ px}$ (reducción frente a los $0.4364\text{ px}$ de v10).
* **Discrepancia Máxima:** $0.8756\text{ px}$ (SubAp 4).
* **Desviación Estándar:** $0.2042\text{ px}$.

### B. Coeficientes Zernike Reconstruidos (rad)

| Modo | Inyectado (Teórico) | CoG (Clásico) | SpotNet-v11 (CNN 5C) | Comportamiento |
| :---: | :---: | :---: | :---: | :---: |
| **Z1 (Piston)** | 1.8850 | 0.0000 | 0.0000 | Insensible (esperado en SH/OVWS) |
| **Z2 (Tip)** | 0.0000 | +0.0001 | -0.1114 | Acoplamiento residual bajo |
| **Z3 (Tilt)** | 0.0000 | -0.0000 | -0.0285 | Acoplamiento residual mínimo |
| **Z4 (Defocus)** | **0.0000** | **-0.3438** | **-0.2575** | **SpotNet reduce 25% el falso acoplamiento** |
| **Z5 (Astig. Obl)**| **9.4248** | **5.2910** | **5.3187** | **SpotNet captura mayor amplitud** |
| **Z6 (Astig. Vert)**| **5.0265** | **1.9539** | **1.9817** | **SpotNet captura mayor amplitud** |
| **Z7 (Coma)** | 0.0000 | +0.0001 | -0.0081 | Acoplamiento prácticamente nulo |
| **Z8 (Coma)** | 0.0000 | -0.0000 | -0.0037 | Acoplamiento prácticamente nulo |
| **Z9 (Trefoil)** | 0.0000 | 0.0000 | -0.0006 | Acoplamiento prácticamente nulo |
| **Z10 (Trefoil)**| 0.0000 | 0.0000 | -0.0197 | Acoplamiento prácticamente nulo |

### C. Métrica Global de Frente de Onda
* **RMSE Fase Reconstruida (CoG):** $0.2349\text{ rad}$
* **RMSE Fase Reconstruida (SpotNet-v11):** **$0.2265\text{ rad}$** *(Mejora absoluta de $+3.6\%$ en calidad de reconstrucción global)*.

---

## 3. Guía de Ajuste y Recomendaciones de Hiperparámetros para Futuras Versiones

1. **Learning Rate Inicial (`--lr`):**
   * El valor actual de `1e-4` demostró ser óptimo para `AdamW`.
   * En las épocas 1 a 10 hubo cierta oscilación en validación ($0.70\text{ px}$ en época 9). Para estabilizar el arranque temprano, se podría implementar un **Warmup lineal de 3 épocas** (`1e-5` a `1e-4`).
2. **Número de Épocas (`--epochs`):**
   * Con 152.000 parches, 30 épocas son suficientes. El mínimo de pérdida se alcanzó en la época 29.
   * Si se entrena por 40 o 50 épocas, se recomienda bajar `eta_min` a `1e-7` para evitar saltos residuales.
3. **Pérdida `SmoothL1Loss` (`--beta`):**
   * `beta=1.0` funcionó correctamente. Si se busca aún mayor precisión fina en el rango subpíxel ($< 0.1\text{ px}$), se puede probar `beta=0.5`.
4. **Data Augmentation:**
   * Agregar pequeñas rotaciones aleatorias ($\pm 5^\circ$) o ruido gaussiano de sensor (SNR = 20-30 dB) forzará a la CNN a distanciarse sustancialmente de CoG en escenarios con ruido real.
