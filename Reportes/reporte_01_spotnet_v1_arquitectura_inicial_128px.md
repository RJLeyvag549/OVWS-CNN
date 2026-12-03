# Reporte de Arquitectura y Resultados Experimentales - SpotNet v1.0

Este documento contiene el registro oficial de la arquitectura de la red neuronal **CoordConv SpotNet 1:1** y los resultados comparativos frente al algoritmo tradicional de **Centros de Gravedad (CoG)** en el conjunto de prueba independiente (10% Test Set, 9,500 parches de $128 \times 128$ píxeles).

---

## 1. Arquitectura Completa de la Red Neuronal (SpotNet v1.0)

La red fue construida en **PyTorch** para procesar parches a resolución nativa 1:1 ($128 \times 128$ píxeles) sin pérdidas por redimensionamiento (downsampling), incorporando el módulo **CoordConv** para regresión de coordenadas espaciales.

### Diagrama de Capas y Flujo de Tensores

```
Entrada: Parche Gris (Batch, 1, 128, 128)
   │
   ▼
[ Módulo AddCoords (CoordConv) ] ──> Genera cuadrículas X, Y en [-1, 1] ──> Tensor (Batch, 3, 128, 128)
   │
   ▼
[ Bloque Convolucional 1 ] ──> Conv2d(3->32, k=3, s=1, p=1) + BatchNorm2d + LeakyReLU(0.1) + MaxPool2d(2) ──> (Batch, 32, 64, 64)
   │
   ▼
[ Bloque Convolucional 2 ] ──> Conv2d(32->64, k=3, s=1, p=1) + BatchNorm2d + LeakyReLU(0.1) + MaxPool2d(2) ──> (Batch, 64, 32, 32)
   │
   ▼
[ Bloque Convolucional 3 ] ──> Conv2d(64->128, k=3, s=1, p=1) + BatchNorm2d + LeakyReLU(0.1) + MaxPool2d(2) ──> (Batch, 128, 16, 16)
   │
   ▼
[ Bloque Convolucional 4 ] ──> Conv2d(128->128, k=3, s=1, p=1) + BatchNorm2d + LeakyReLU(0.1) + AdaptiveAvgPool2d((4,4)) ──> (Batch, 128, 4, 4)
   │
   ▼
[ Cabeza de Regresión ] ──> Flatten() (2048) ──> Linear(2048->128) + LeakyReLU(0.1) + Dropout(0.1) ──> Linear(128->2)
   │
   ▼
Salida: Coordenadas del Centroide Local [y_local, x_local] (Batch, 2)
```

### Especificaciones de Hiperparámetros (v1.0)

| Parámetro | Configuración en v1.0 | Descripción / Función |
| :--- | :--- | :--- |
| **Resolución de Entrada** | $128 \times 128$ píxeles (Escala 1:1) | Sin pérdidas por downsampling. |
| **Módulo de Entrada** | `AddCoords()` (CoordConv) | Añade explícitamente coordenadas $[-1, 1]$ a la imagen. |
| **Normalización** | `BatchNorm2d` en cada bloque | Estabiliza las activaciones y acelera el entrenamiento. |
| **Función de Activación** | `LeakyReLU(negative_slope=0.1)` | Evita el problema de *Dying ReLU*. |
| **Función de Pérdida** | `nn.SmoothL1Loss(beta=1.0)` | Pérdida de Huber con cambio de régimen exactamente a 1 píxel. |
| **Optimizador** | `AdamW(lr=1e-3, weight_decay=1e-4)` | Optimizador con decaimiento de peso. |
| **Programador de LR** | `ReduceLROnPlateau(factor=0.5, patience=3)` | Reduce tasa de aprendizaje al estancarse la pérdida. |
| **Hardware de Entrenamiento**| **NVIDIA GeForce RTX 3050 Laptop GPU** | Aceleración por hardware CUDA en PyTorch. |

---

## 2. Resultados Experimentales en Test Set (9,500 Parches Independientes)

Evaluación ciega realizada sobre el **10% de prueba** (9,500 parches independientes que la red nunca vio en el entrenamiento).

### Tabla Comparativa de Resultados

| Métrica de Error | CoG Tradicional (Analítico) | CoordConv SpotNet 1:1 (Red Neuronal) | Ganancia de Precisión |
| :--- | :--- | :--- | :--- |
| **Error Euclidiano Promedio** | **0.618873 píxeles** | **0.188151 píxeles** | **0.430722 px (3.28 veces mejor)** |
| **Error Mediano** | **0.358691 píxeles** | **0.156811 píxeles** | **0.201880 px (2.28 veces mejor)** |
| **Desviación Estándar** | **0.777148 píxeles** | **0.135145 píxeles** | **0.642003 px (5.75 veces más estable)** |

---

## 3. Experimento Recomendado: Modificación del Optimizador (v2.0)

Para reducir aún más el error de **0.188 píxeles hacia $< 0.10$ píxeles**, se recomienda modificar el optimizador y la tasa de aprendizaje de la siguiente manera:

1. **Reducir la Tasa de Aprendizaje Inicial:** Cambiar `lr = 1e-3` a **`lr = 3e-4` (0.0003)** para evitar que la red dé saltos grandes alrededor del mínimo sub-píxel.
2. **Programador Cosenoidal (`CosineAnnealingLR`):** Enfriar la tasa de aprendizaje suavemente desde `3e-4` hasta `1e-6` en 30 épocas para afinar las últimas épocas.
