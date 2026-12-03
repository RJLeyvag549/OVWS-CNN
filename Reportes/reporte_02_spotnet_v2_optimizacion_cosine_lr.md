# Reporte de Arquitectura y Resultados - SpotNet v2.0

Este documento registra la arquitectura de la red neuronal **CoordConv SpotNet 1:1 (Versión v2.0)** y los resultados comparativos frente al algoritmo tradicional de **Centros de Gravedad (CoG)** y la versión v1.0 sobre el conjunto de prueba independiente (10% Test Set, 9,500 parches de $128 \times 128$ píxeles).

---

## 1. Configuración de Optimización (v1.0 vs v2.0)

| Hiperparámetro | Versión v1.0 | Versión v2.0 (Optimizado) | Justificación Técnica |
| :--- | :--- | :--- | :--- |
| **Tasa de Aprendizaje Inicial** | `lr = 1e-3` (0.001) | **`lr = 3e-4` (0.0003)** | Pasos de gradiente más finos para evitar oscilaciones en la zona subpíxel. |
| **Programador de LR** | `ReduceLROnPlateau` | **`CosineAnnealingLR`** | Enfriamiento cosenoidal continuo hasta $\eta_{\min} = 10^{-6}$. |
| **Función de Pérdida** | `SmoothL1Loss(beta=1.0)` | `SmoothL1Loss(beta=1.0)` | Régimen cuadrático para errores $< 1$ px. |
| **Optimizador Base** | `AdamW(weight_decay=1e-4)` | `AdamW(weight_decay=1e-4)` | Regularización desacoplada para evitar sobreajuste. |
| **Épocas de Entrenamiento** | 30 épocas | 30 épocas | Mismo presupuesto computacional. |

---

## 2. Resultados Comparativos en el Conjunto de Prueba (9,500 Parches Independientes)

### Tabla de Desempeño Experimental

| Métrica de Error | CoG Tradicional | SpotNet v1.0 (`lr=1e-3`) | **SpotNet v2.0 (`lr=3e-4` + Cosine)** | Diferencia vs CoG |
| :--- | :--- | :--- | :--- | :--- |
| **Error Euclidiano Promedio** | **0.618873 px** | 0.188151 px | **0.142074 px** | **-0.4768 px (-77.0%)** |
| **Error Mediano** | **0.358691 px** | 0.156811 px | **0.111859 px** | **-0.2468 px (-68.8%)** |
| **Desviación Estándar** | **0.777148 px** | 0.135145 px | **0.110941 px** | **-0.6662 px (-85.7%)** |

---

## 3. Conclusiones

1. **Mejora sobre v1.0:** Reducir la tasa de aprendizaje inicial a `3e-4` y aplicar enfriamiento cosenoidal disminuyó el error promedio en un **24.5%** respecto a v1.0 (de 0.188 px a 0.142 px).
2. **Distribución del Error:** El 50% de las estimaciones de SpotNet v2.0 presentan un error inferior a **0.112 píxeles**, alcanzando precisión subpíxel adecuada para aplicaciones en óptica adaptativa.
3. **Dispersión:** La desviación estándar de **0.110 píxeles** es significativamente menor que la de CoG ($0.777\text{ px}$), demostrando mayor consistencia ante aberraciones severas.
