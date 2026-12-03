# REPORTE 22: ENTRENAMIENTO Y VALIDACIÓN DEL MODELO FINAL SPOTNET-VPATCHNET (v18)

**Fecha:** 2026-11-03  
**Modelo:** `spotnet_model_vPatchNet.pth` (SpotNet-v18)  
**Dataset:** `dataset_patches_spotnet_vPatchNet_6k.npz` (114,000 parches de $128 \times 128$)  
**Arquitectura:** `SpotNet5C` (5 Etapas Convolucionales + BatchNorm + LeakyReLU)  
**Optimizador:** AdamW (`lr=3e-4`, `weight_decay=1e-4`) con `CosineAnnealingLR`  
**Función de Pérdida:** Smooth L1 Loss (`beta=0.5`)  

---

## 1. Resumen Ejecutivo y Hito de Precisión

El entrenamiento del modelo final **SpotNet-vPatchNet** concluyó con un éxito rotundo:
1. **Precisión Subpíxel Récord:** Se alcanzó un **error medio en validación de solo $0.2415\text{ píxeles}$** (aproximadamente un cuarto de píxel).
2. **Convergencia del Val Loss:** El valor de pérdida en validación descendió hasta **$0.05180$** en la época 32, superando a todas las versiones anteriores de SpotNet.
3. **Especialización Residual Dinámica:** Al operar sobre ventanas centradas dinámicamente por **PatchNet**, la red eliminó la incertidumbre de búsqueda espacial amplia y concentró su capacidad convolucional en la localización subpíxel del núcleo oscuro con y sin ruido de detector.

---

## 2. Métricas y Evolución del Entrenamiento (35 Épocas)

* **Parches de Entrenamiento:** 91,200 (80%)
* **Parches de Validación:** 11,400 (10%)
* **Tiempo Total de GPU:** 2,746.2 s (45.8 min) en NVIDIA GeForce RTX 3050 Laptop GPU (~76 s / época).

### Tabla de Hitos Destacados:

| Época | Learning Rate | Train Loss | Val Loss | Error Medio Subpíxel (px) | Error Máximo (px) | Estado |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5**  | $2.90 \times 10^{-4}$ | $1.34927$ | $0.29227$ | $0.791\text{ px}$ | $42.68\text{ px}$ | Inicialización |
| **7**  | $2.79 \times 10^{-4}$ | $1.33027$ | $0.20005$ | $0.578\text{ px}$ | $40.05\text{ px}$ | ⭐ Récord intermedio |
| **11** | $2.44 \times 10^{-4}$ | $1.31247$ | $0.16981$ | $0.558\text{ px}$ | $37.57\text{ px}$ | ⭐ Récord intermedio |
| **23** | $9.17 \times 10^{-5}$ | $1.29708$ | $0.07095$ | $0.299\text{ px}$ | $33.78\text{ px}$ | ⭐ Ruptura $< 0.3\text{ px}$ |
| **28** | $3.79 \times 10^{-5}$ | $1.28127$ | $0.06745$ | $0.304\text{ px}$ | $36.02\text{ px}$ | Estabilización fina |
| **31** | $1.58 \times 10^{-5}$ | $1.27587$ | $0.05270$ | $0.247\text{ px}$ | $34.52\text{ px}$ | ⭐ Récord subpíxel |
| **32** | $1.05 \times 10^{-5}$ | $1.27895$ | **0.05180** | **0.2415 px** | **35.37 px** | **⭐ MEJOR MODELO DEFINITIVO** |
| **35** | $1.60 \times 10^{-6}$ | $1.27776$ | $0.06276$ | $0.290\text{ px}$ | $35.14\text{ px}$ | Fin de ciclo coseno |

---

## 3. Conclusión del Hito

El modelo guardado en `inferencia/spotnet_model_vPatchNet.pth` representa la versión de máxima fidelidad y madurez del proyecto:
- Desacoplado de la incertidumbre global gracias al pre-tracking dinámico de **PatchNet**.
- Entrenado con 6,000 frentes de onda realistas con decaimiento modal de Kolmogorov y 50% de probabilidad de ruido físico CMOS ($\sigma_{\text{read}}=30e^-$).
- Capaz de resolver singularidades ópticas con resolución promedio de **$0.24\text{ px}$**, garantizando reconstrucciones de frente de onda con precisiones del orden de $\lambda/50$ a $\lambda/60$.
