# Reporte 23: Registro de Entrenamiento SpotNet v19 (Modal Dropout + Ruido CMOS Ampliado + Jittering Controlado)

**Fecha de Ejecución:** 06 de Noviembre de 2026  
**Dispositivo:** NVIDIA GeForce RTX 3050 Laptop GPU (4.00 GB VRAM)  
**Entorno:** PyTorch 2.6 CUDA, Windows 11  
**Dataset Utilizado:** `inferencia/dataset_patches_128_v19.npz` (11.60 GB, 190,000 parches)  
**Modelo Guardado:** `inferencia/spotnet_model_v19.pth`  

---

## 1. Parámetros del Entrenamiento
* **Arquitectura:** `SpotNet5C` (5 bloques convolucionales + canales continuos `CoordConv` + `BatchNorm` + `LeakyReLU(0.1)` + `AdaptiveAvgPool2d((4, 4))`).
* **Modo de Entrenamiento:** **Desde Cero (Opción B)** con inicialización estocástica de pesos.
* **Muestras de Entrenamiento:** 152,000 parches ($128 \times 128$).
* **Muestras de Validación:** 19,000 parches ($128 \times 128$).
* **Épocas:** 35 épocas totales.
* **Warmup:** 5 épocas iniciales con `LinearLR` (factor de inicio 0.1 a 1.0).
* **Decaimiento de LR:** `CosineAnnealingLR` desde $5.0 \times 10^{-4}$ hasta $1.0 \times 10^{-6}$.
* **Optimizador:** `AdamW` (learning rate base $5.0 \times 10^{-4}$, weight decay $1.0 \times 10^{-4}$).
* **Función de Pérdida:** `SmoothL1Loss` ($\beta = 1.0$, Huber Loss).
* **Tamaño de Lote (Batch Size):** 64.
* **Tiempo Total de Cómputo:** **86.60 minutos** (~2.47 min por época).

---

## 2. Métricas y Evolución de Convergencia

A medida que el *Cosine Annealing* redujo la tasa de aprendizaje por debajo de $1.0 \times 10^{-4}$, la red se estabilizó drásticamente, superando la fase de oscilación inicial y alcanzando **precisión subpíxel récord**:

### Hitos de la Pérdida de Validación (*Validation Loss*):
* **Época 01:** `Val Loss: 0.05623` (RMSE: $0.339\text{ px}$) $\rightarrow$ Primer checkpoint.
* **Épocas 03 a 15:** Zona de exploración de gradientes altos ($LR \approx 4.0 \times 10^{-4}$), oscilaciones transitorias de validación entre $0.20$ y $1.16\text{ px}$.
* **Época 17:** `Val Loss: 0.02930` (RMSE: $0.242\text{ px}$) $\rightarrow$ Quiebre de la barrera de $0.25\text{ px}$.
* **Época 30:** `Val Loss: 0.02663` (RMSE: $0.231\text{ px}$) $\rightarrow$ Afinado fino.
* **Época 33 (Mejor Modelo Definitivo):**
  $$\mathbf{\text{Val Loss} = 0.014673} \quad \longrightarrow \quad \mathbf{\text{RMSE}_{\text{val}} = 0.171\text{ px}}$$

---

## 3. Tabla Resumen de Épocas Clave

| Época | Learning Rate | Train Loss | Train RMSE (px) | Val Loss | Val RMSE (px) | Estado |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | $1.40 \times 10^{-4}$ | 5.91987 | 14.171 | 0.05623 | 0.339 | [* Mejor Guardado] |
| 05 | $5.00 \times 10^{-4}$ | 1.16758 | 2.012 | 0.12072 | 0.493 | Fin del Warmup |
| 10 | $4.67 \times 10^{-4}$ | 1.13439 | 1.972 | 0.19275 | 0.623 | Exploración |
| 17 | $3.28 \times 10^{-4}$ | 1.10380 | 1.930 | 0.02930 | 0.242 | [* Mejor Guardado] |
| 23 | $1.73 \times 10^{-4}$ | 1.07839 | 1.898 | 0.03631 | 0.270 | Régimen Estable |
| 30 | $3.44 \times 10^{-5}$ | 1.05975 | 1.875 | 0.02663 | 0.231 | [* Mejor Guardado] |
| **33** | $\mathbf{6.45 \times 10^{-6}}$ | **1.05649** | **1.869** | $\mathbf{0.01467}$ | $\mathbf{0.171}$ | **[* MODELO DEFINITIVO]** |
| 35 | $1.00 \times 10^{-6}$ | 1.04888 | 1.860 | 0.02011 | 0.200 | Convergencia Final |

---

## 4. Análisis Crítico de los Resultados

1. **Superación Exitosa de la Paradoja de Sobreajuste (v18 vs v19):**
   * En SpotNet v18, el modelo memorizó el centro exacto $(64, 64)$ y colapsaba ante pequeños errores de centrado.
   * En SpotNet v19, gracias al **Jittering Controlado ($\pm 5.0\text{ px}$)**, el modelo aprendió a localizar el centroide subpíxel con un error de apenas **$0.171\text{ píxeles}$** sin importar si el spot está en el centro o desplazado.
2. **Robustez ante Ruido CMOS:**
   * El dataset v19 contiene **70% de parches severamente ruidosos** ($\sigma_{\text{read}} \in [25, 35]\,e^-$, flujos bajos y exposiciones variables). 
   * Alcanzar un RMSE de $0.171\text{ px}$ bajo este nivel de ruido confirma la efectividad de las 5 capas convolucionales y la activación `LeakyReLU(0.1)`.
3. **Modal Dropout Asimilado:**
   * Al incluir 30% de modos puros ($Z_2$ a $Z_{10}$), 20% combinaciones parciales, 40% Kolmogorov y 10% casi planos, el modelo está preparado para competir directamente contra CoG tanto en turbulencia caótica como en aberraciones simétricas puras (Defocus, Astigmatismo).

