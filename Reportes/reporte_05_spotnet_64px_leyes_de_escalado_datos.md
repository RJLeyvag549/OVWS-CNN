# Experimento: Curva de Aprendizaje por Escala de Datos (SpotNet 64x64)

## Contexto

SpotNet es una red neuronal convolucional con CoordConv entrenada para localizar
spots de un frente de onda Shack-Hartmann con precisión sub-pixel en parches 64x64.

Luego de optimizar la arquitectura (LeakyReLU) y la función de pérdida (SmoothL1Loss, $\beta=1.0$),
se evaluó experimentalmente la **curva de escalado de datos (*Data Scaling Law*)** entrenando con 5k, 10k, 25k y 50k muestras (wavefronts).

---

## Resultados del Experimento en Test Set Fresco

Evaluación ciega sobre un conjunto de prueba independiente de **3,800 parches** generados a partir de 2,000 frentes de onda aleatorios nunca vistos durante el entrenamiento (`dataset_compare_fresh.npz`).

| Etapa | Muestras Totales | Parches de Entrenamiento (80%) | Error Promedio | Mediana | Std Dev | % < 0.05px | Tiempo Entrenamiento |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 - SpotNet 5k**  | 5,000  | 76,000  | 0.076823 px | **0.063265 px** | 0.084513 px | **36.34%** | ~8.7 min |
| **2 - SpotNet 10k** | 10,000 | 152,000 | 0.085849 px | 0.073239 px | 0.075515 px | 26.26% | ~17.5 min |
| **3 - SpotNet 25k** | 25,000 | 380,000 | 0.081655 px | 0.073228 px | 0.061718 px | 23.82% | ~46.9 min |
| **4 - SpotNet 50k** | 50,000 | 760,000 | **0.076637 px** | 0.068638 px | **0.058687 px** | 28.21% | ~192.6 min |

*(Referencia CoG Tradicional: Error Promedio: 0.269149 px | Mediana: 0.213858 px | Std: 0.209033 px)*

---

## Conclusiones del Estudio

1. **Veredicto:** **SpotNet 50k es el modelo ganador para producción.** Aunque el modelo 5k tiene una mediana competitiva, el modelo de 50k reduce la desviación estándar en un **30.5%** (de 0.0845 px a 0.0587 px) y logra el mejor error promedio absoluto (0.0766 px), eliminando predicciones erráticas en frentes de onda complejos.
2. **Eficiencia en Pocos Datos:** El modelo de 5k converge extraordinariamente rápido y es ideal para experimentación y calibraciones rápidas.
3. **Punto Óptimo de Producción:** El dataset de 50k (760k parches) ofrece la máxima regularidad y estabilidad para control en bucle cerrado.
