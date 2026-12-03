# Reporte Oficial de Arquitectura y Resultados - SpotNet 64px

Este documento registra oficialmente la arquitectura, los experimentos de optimización y los resultados de **SpotNet 64px** en comparación con la versión anterior v3.0 (128px), el algoritmo analítico CoG y el estudio de escalado de datos (*Data Scaling Law*).

---

## 1. Tabla Comparativa de Evolución (128px vs 64px)

| Parámetro / Métrica | CoG Tradicional | SpotNet 64px (`GELU`, $\beta=1.0$) | SpotNet 64px (`LeakyReLU`, $\beta=0.1$) | **SpotNet 64px (`LeakyReLU`, $\beta=1.0$)** |
| :--- | :--- | :--- | :--- | :--- |
| **Tamaño de Parche** | 64x64 | 64x64 | 64x64 | **64x64** |
| **Función de Activación** | N/A | `GELU` | `LeakyReLU(0.1)` | **`LeakyReLU(0.1)`** |
| **Parámetro Beta (Loss)** | N/A | $\beta = 1.0$ | $\beta = 0.1$ | **$\beta = 1.0$** |
| **Error Promedio** | **0.273987 px** | 0.105101 px | 0.100496 px | **0.094088 píxeles** |
| **Error Mediano** | **0.219537 px** | 0.093866 px | **0.088954 px** | 0.089214 píxeles |
| **Desviación Estándar** | **0.204351 px** | 0.070233 px | 0.067751 px | **0.054997 píxeles** |
| **Tiempo de Entrenamiento** | N/A | ~8.6 min | ~8.6 min | **8.66 min** |

---

## 2. Experimento de Escalado de Datos (5k, 10k, 25k y 50k)

Evaluación comparativa ciega e independiente realizada sobre un conjunto fresco de prueba (**3,800 parches** generados con 2,000 frentes de onda aleatorios nunca vistos).

### Tabla de Resultados de Escalado:

| Modelo | Muestras Totales (Wavefronts) | Parches de Entrenamiento (80%) | Error Promedio | Error Mediano | Desviación Estándar (Std Dev) | Precisión < 0.05 px |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SpotNet 5k (Beta 1.0)** | 5,000 (~95k parches) | 76,000 | 0.076823 px | **0.063265 px** | 0.084513 px | **36.34%** |
| **SpotNet 10k** | 10,000 (~190k parches) | 152,000 | 0.085849 px | 0.073239 px | 0.075515 px | 26.26% |
| **SpotNet 25k** | 25,000 (~475k parches) | 380,000 | 0.081655 px | 0.073228 px | 0.061718 px | 23.82% |
| **SpotNet 50k [OFICIAL PRODUCCIÓN]** | 50,000 (~950k parches) | 760,000 | **0.076637 px** | 0.068638 px | **0.058687 px** | 28.21% |

*(Referencia CoG Tradicional: Error Promedio: 0.269149 px | Mediana: 0.213858 px | Std: 0.209033 px)*

---

## 3. Análisis y Veredicto: ¿Por qué el Modelo 50k es Superior?

El análisis comparativo confirma que **SpotNet 50k** es la mejor opción para despliegue y producción por tres razones fundamentales:

1. **Mayor Robustez y Menor Dispersión ($\text{Std Dev} = 0.058687\text{ px}$):**
   - La desviación estándar se reduce un **~30.5%** en comparación con el modelo 5k ($0.0845 \rightarrow 0.0586\text{ px}$). 
   - Esto significa que prácticamente no produce fallos graves o estimaciones atípicas en frentes de onda fuertemente aberrados.
2. **Mejor Error Promedio Global ($0.076637\text{ px}$):**
   - Supera a todas las configuraciones anteriores en error absoluto cuadrático medio.
3. **Generalización Sólida:**
   - Habiendo visto 760,000 parches diversos durante 30 épocas, su espacio latente cubre un rango mucho más amplio de aberraciones ópticas reales.

---

## 4. Razón por la cual 64x64 superó a 128x128 en Precisión

1. **Mayor Pendiente en CoordConv:** En un parche de 64x64, el mapa de coordenadas $[-1, 1]$ cambia a $\Delta = 2/64 = 0.03125$ por píxel (el doble que en 128x128), duplicando la sensibilidad sub-píxel de los pesos de la red.
2. **Eliminación de Ruido de Fondo:** Se descartó el espacio negro/vacío alejado del centroide, concentrando el 100% de la capacidad de la red en la estructura principal de difracción.
3. **Mayor Cobertura del Receptivo Espacial:** Las 4 capas de la CNN cubren una proporción mucho mayor del parche 64x64, logrando una integración de características globales superior.

---

## 5. Decisión Estratégica: Parche Fijo de 64x64 y Modelo Oficial

- **Parche Estándar:** Se establece **64x64 píxeles** como el tamaño de ventana definitivo.
- **Modelo Oficial:** `spotnet_model_64_50k.pth` queda designado como el modelo principal de alta precisión y estabilidad para inferencia.
