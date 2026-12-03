# Balance Técnico: Problemas Resueltos en el Proyecto OVWS (DeepOVWS)

La propuesta base inicial para el sensor OVWS ($l=1$) consistía en un enfoque tradicional: **ventanas de recorte estáticas fijas en las coordenadas nominales** y cálculo de centroides mediante **Centro de Gravedad (CoG / First Moments)**.

A continuación se detallan los **7 grandes problemas resueltos** a lo largo de la investigación y documentados en los reportes experimentales:

---

### 1. El Dilema del Vórtice Óptico en CoG: "El núcleo oscuro sin fotones"
* **El Problema Original:** 
  A diferencia de un sensor Shack-Hartmann convencional (donde el haz es un spot Gaussiano brillante con un pico central bien definido), el sensor OVWS genera una **singularidad de fase ($l=1$)**, lo que produce una **corona de luz con un cero estricto de intensidad en el centro**. 
  El algoritmo tradicional de Centro de Gravedad pondera la posición por la intensidad:
  $$\vec{r}_{\text{CoG}} = \frac{\sum I_i \, \vec{r}_i}{\sum I_i}$$
  Al no haber luz en el centro, el cálculo de CoG depende exclusivamente de la simetría del anillo exterior. Cualquier coma, astigmatismo fuerte o aberración asimétrica deforma el anillo, sesgando el centroide hacia la región con más fotones en lugar de apuntar a la singularidad de fase real.
* **La Solución (SpotNet CNN):** 
  SpotNet aprende las características morfológicas y topológicas completas de la dona óptica mediante convoluciones profundas, estimando **la posición exacta del cero de fase (núcleo oscuro subpíxel)** de forma invariante a las asimetrías de intensidad del anillo.

---

### 2. Ruido Realista de Detector CMOS y Colapso por Negativos (Reportes #14 y #15)
* **El Problema Original:** 
  En condiciones de baja iluminación ($\Phi \sim 5 \times 10^6$ fotones/s), el sensor físico de cámara sufre ruido de disparo Poisson y ruido de lectura gaussiano ($\sigma_{\text{read}} = 30\,e^-$), produciendo fondos ruidosos y píxeles con valores negativos tras la sustracción de offset de la cámara.
  - El algoritmo CoG convencional requiere calibrar un umbral artificial (*thresholding*). Si el umbral es muy bajo, el ruido de lectura destruye el cálculo; si es muy alto, corta partes de la corona.
  - Modelos CNN ingenuos (como SpotNet-v14) colapsaban al ver números negativos de lectura ($-208\%$ de error vs CoG).
* **La Solución (SpotNet-v15):** 
  Se entrenó con inyección física continua de ruido de lectura y Poisson, regularización por ruido y capas que desacoplan el piso de ruido. SpotNet-v15 logró una **reducción de error de reconstrucción de hasta $+68.7\%$ a $+76.2\%$ frente a CoG**, alcanzando calidad récord de $0.111\text{ rad}$ ($\approx \lambda/56$) **sin necesidad de calibrar ningún umbral manual**.

---

### 3. El Problema del Desborde de Parche y Crosstalk por Aberración Severa (Reporte #17)
* **El Problema Original (Ventanas Estáticas):** 
  En el sistema clásico, las 19 cajas de recorte se ubicaban en las coordenadas teóricas de calibración fija (`ref_centroids`).
  Bajo turbulencias moderadas a severas (frentes de onda atmosféricos con $Z_3, Z_6, Z_8 \ge 2\lambda$), los vórtices experimentan desplazamientos mecánicos de $40\text{ a } 80\text{ píxeles}$.
  - El vórtice tocaba el borde o se salía de la ventana de $128\text{ px}$.
  - La ventana fija comenzaba a capturar la dona de la subapertura vecina (**Crosstalk inter-pupilar**).
  - El error RMS se disparaba a más de $7.33\text{ rad}$ por pérdida de información (truncamiento de bordes).
* **La Solución:** 
  La necesidad de un sistema de **Pre-tracking Dinámico**, que reposicione las 19 ventanas en tiempo real antes de llamar a SpotNet.

---

### 4. El Colapso de Algoritmos Clásicos de Pre-Tracking: "Spot Swapping" (Reporte #18)
* **El Problema del Pre-Tracking Clásico (Algoritmo Húngaro / Morfología):** 
  Una alternativa no-red es usar filtrado morfológico de máximos locales y emparejarlos con el Algoritmo Húngaro de asignación bipartita (`linear_sum_assignment`).
  - **Fallo Catastrófico:** Cuando dos spots se aproximaban debido a fuerte coma y astigmatismo, el extractor de picos fusionaba las coronas y perdía un spot. El algoritmo de asignación se veía obligado a emparejar subaperturas periféricas con spots ubicados a **más de 220 píxeles de distancia** (mayor que la separación entre pupilas $\sim 171\text{ px}$).
  - Esto generó *Spot Swapping* (intercambio falso de vórtices), produciendo gradientes aberrantes masivos y destruyendo la reconstrucción modal: **RMSE de $16.02\text{ rad}$** (alucinando modos espurios de $Z_2 \approx +28\text{ rad}$).
* **La Solución (PatchNet - CNN Global con CoordConv):** 
  PatchNet analiza la imagen global completa del plano de Fourier ($512 \times 512$). Al tener canales de coordenadas cartesianas integrados (**CoordConv**) y un campo receptivo global:
  - Entiende la geometría hexagonal del sensor completa como un sistema acoplado.
  - **Es inmune al Spot Swapping:** la red nunca intercambia un spot por otro lejano porque conoce la topología global del sensor.
  - Redujo el error de $16.02\text{ rad}$ (Húngaro) y $7.33\text{ rad}$ (Fijo) a **$2.74\text{ rad}$**, salvando la reconstrucción del frente de onda.

---

### 5. Consistencia Matemática: Ground Truth Analítico Cartesiano vs Polar (Reporte #11)
* **El Problema Original:** 
  Al inicio del proyecto, las etiquetas teóricas de entrenamiento se aproximaban con derivadas numéricas o en coordenadas polares $(\rho, \theta)$, lo que generaba singularidades en el origen ($\rho \to 0$) y discrepancias entre la derivada teórica de fase y el centroide físico registrado en el sensor.
* **La Solución:** 
  Se derivó e implementó la matriz analítica cartesiana exacta de Zernike en coordenadas ortogonales $(\partial Z_j / \partial x, \partial Z_j / \partial y)$ y se corrigió la métrica de evaluación formal según el estándar internacional de **Korzeniewska et al. (2026)**, garantizando que el dataset de entrenamiento sea matemáticamente riguroso y libre de sesgos de discretización.

---

### 6. Desacople de Escala y Jerarquía de Dos Etapas: Global (PatchNet) + Local (SpotNet)
* **El Problema de Escalar un Modelo Monolítico:** 
  Intentar que una sola red neuronal resuelva a la vez:
  1. Encontrar dónde están los 19 spots en una imagen completa de $4320 \times 4320$ px.
  2. Determinar la posición subpíxel micrométrica con precisión decimal.
  Es computacionalmente inviable y produce modelos poco precisos en escalas micrométricas.
* **La Solución Arquitectónica (Coarse-to-Fine Pipeline):** 
  El proyecto dividió el problema en dos redes complementarias e independientes:
  - **PatchNet (Etapa Gruesa / Coarse):** Resuelve la búsqueda global en el plano completo reducido a 512, guiando las cajas con error $< 1\text{ px}$.
  - **SpotNet (Etapa Fina / Fine):** Actúa como un microscopio dedicado que solo procesa el parche de $128 \times 128$ centrado, especializándose al 100% en la precisión subpíxel.

---

### 7. Cuello de Botella de Hardware: Desbordes de RAM y Optimización por GPU
* **El Problema:** 
  Simular el plano óptico real requería propagar matrices de $4320 \times 4320$ en precisión compleja. En CPU (`multiprocessing`), esto saturaba la memoria RAM de Windows ($> 5\text{ GB}$ concurrentes), provocando bloqueos y caídas por `_ArrayMemoryError`.
* **La Solución:** 
  Se trasladó el motor de transformada de Fourier y el pre-tracking a la GPU NVIDIA mediante PyTorch CUDA:
  - El tiempo de propagación se redujo de **$\sim 1.2\text{ s}$ por frente de onda a solo $18\text{ ms}$**.
  - El consumo de memoria se confinó a 355 MB en VRAM, permitiendo generar decenas de miles de frentes de onda de entrenamiento sin un solo error de memoria.

---

### Matriz de Comparación: Estado Previo vs. Proyecto Actual

| Dimensión | Enfoque Previo (CoG + Parche Fijo) | Tu Solución (DeepOVWS: PatchNet + SpotNet vPatchNet) |
| :--- | :--- | :--- |
| **Bajo Ruido CMOS** | Sesgado por píxeles de ruido; requiere calibrar umbrales manuales. | **Invariante y robusto.** Error RMS hasta $76\%$ menor que CoG sin umbrales. |
| **Vórtice Óptico (Cero central)** | Asimetría de fotones desplaza el centroide fuera del vórtice real. | Convoluciones reconocen el núcleo topológico oscuro con exactitud. |
| **Turbulencia Severa** | Pérdida de spot por desborde del parche fijo ($128\text{ px}$) y crosstalk. | **PatchNet rastrea dinámicamente** los 19 spots en todo el detector. |
| **Régimen de Colisión** | El Algoritmo Húngaro clásico colapsa por *Spot Swapping* ($220\text{ px}$). | PatchNet con **CoordConv** mantiene la coherencia física y topológica del retículo. |
| **Velocidad de Cómputo** | **Muy rápido** (operaciones aritméticas vectorizadas elementales). | Requiere inferencia de red neuronal en GPU (unos milisegundos más), pero a cambio de **inmunidad a fallos topológicos y precisión subpíxel superior**. |

