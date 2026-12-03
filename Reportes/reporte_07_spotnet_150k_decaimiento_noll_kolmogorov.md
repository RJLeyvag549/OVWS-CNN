# Reporte Oficial - SpotNet 64px Noll Universal (150k Muestras Multi-Escala)

Este documento registra oficialmente los resultados del entrenamiento, la arquitectura y los fundamentos físicos del modelo **SpotNet 64px Noll Universal (`spotnet_model_64_150k_noll_universal.pth`)**, entrenado sobre un conjunto masivo de **150,000 frentes de onda (2,850,000 parches)** incorporando la **varianza formal de Noll (1976)** y turbulencia multi-escala severa ($\text{Turbulencia} \in [0.10, 4.00]$).

---

## 1. Resumen del Entrenamiento y Datos

- **Modelo Resultante:** `spotnet_model_64_150k_noll_universal.pth`
- **Tamaño de Ventana / Parche:** 64x64 píxeles (Resolución Nativa 1:1)
- **Datasets Combinados (3 Streams Memory-Mapped):**
  1. `dataset_patches_64_50k.npz` (50k muestras, turbulencia suave $\le 1.2$)
  2. `dataset_patches_64_50k_strong.npz` (50k muestras, turbulencia moderada/fuerte $1.2$ a $4.0$)
  3. `dataset_patches_64_50k_noll_turb4.npz` (50k muestras, varianza formal exacta de Noll $(n+1)^{-11/6}$ y $\text{Turb}_{\max} = 4.0$)
- **Total Muestras:** 150,000 frentes de onda (19 subaperturas por frente)
- **Parches de Entrenamiento (80%):** 2,280,000 parches
- **Parches de Validación (10%):** 285,000 parches
- **Hardware Utilizado:** GPU NVIDIA GeForce RTX 3050 Laptop (CUDA)
- **Tiempo Total de Entrenamiento:** 694.06 minutos (~11.57 horas)
- **Mejor Época:** Época 27 / 30 (`Val Loss` = **0.003129**, `Error Estimado` = **0.0791 px**)

---

## 2. Fundamentos Físicos de Kolmogorov: Varianza Formal de Noll

A diferencia de modelos previos con decaimiento continuo por índice ($j^{-7/6}$), este modelo incorpora la física exacta de anisotropía nula y decaimiento modal por **orden radial polinómico $n$**:

$$\langle a_j^2 \rangle \propto (n + 1)^{-11/6}$$

| Orden Radial $n$ | Modos Noll ($j$) | Denominación Óptica | Factor $(n+1)^{-11/6}$ | Amplitud Máxima ($3\sigma$) |
| :---: | :---: | :--- | :---: | :---: |
| **$n = 0$** | $Z_1$ | Pistón | $0.0000$ | $0.0\ \lambda$ |
| **$n = 1$** | $Z_2, Z_3$ | **Tip ($x$) y Tilt ($y$)** | **$0.2806$** | $\pm 1.80\ \lambda$ |
| **$n = 2$** | $Z_4, Z_5, Z_6$ | **Defocus, Astigmatismos ($45^\circ, 0^\circ$)** | **$0.1336$** | $\pm 0.85\ \lambda$ |
| **$n = 3$** | $Z_7, Z_8, Z_9, Z_{10}$ | **Comas ($x, y$) y Trefoils ($x, y$)** | **$0.0787$** | $\pm 0.50\ \lambda$ |

### Impacto en la Capacidad de la CNN:
1. **Simetría Isótropa Exacta:** Tip ($Z_2$) y Tilt ($Z_3$) tienen exactamente la misma varianza de entrenamiento, eliminando sesgos direccionales en los desplazamientos globales.
2. **Robustez ante Deformaciones Cruzadas:** Al equilibrar la energía de los pares ortogonales ($Z_5/Z_6$, $Z_7/Z_8$, $Z_9/Z_{10}$), la CNN aprende a resolver núcleos de difracción fuertemente elongados y distorsionados por astigmatismos y comas simultáneos.

---

## 3. Registro de Curva de Aprendizaje por Épocas (Todas las Épocas)

| Época | Tasa de Aprendizaje (LR) | Train Loss (Smooth L1) | Val Loss (Smooth L1) | Error Estimado Val (px) | Estado |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **01/30** | 0.000100 | 0.580331 | 0.020662 | 0.2033 px | [Guardado Mejor Modelo] |
| **02/30** | 0.000100 | 0.469801 | 0.027017 | 0.2325 px | - |
| **03/30** | 0.000099 | 0.454191 | 0.020335 | 0.2017 px | [Guardado Mejor Modelo] |
| **04/30** | 0.000098 | 0.441028 | 0.011671 | 0.1528 px | [Guardado Mejor Modelo] |
| **05/30** | 0.000096 | 0.427596 | 0.009360 | 0.1368 px | [Guardado Mejor Modelo] |
| **06/30** | 0.000093 | 0.415371 | 0.009110 | 0.1350 px | [Guardado Mejor Modelo] |
| **07/30** | 0.000091 | 0.404549 | 0.008294 | 0.1288 px | [Guardado Mejor Modelo] |
| **08/30** | 0.000087 | 0.393320 | 0.005636 | 0.1062 px | [Guardado Mejor Modelo] |
| **09/30** | 0.000084 | 0.382359 | 0.008407 | 0.1297 px | - |
| **10/30** | 0.000080 | 0.372535 | 0.005817 | 0.1079 px | - |
| **11/30** | 0.000075 | 0.362415 | 0.011653 | 0.1527 px | - |
| **12/30** | 0.000071 | 0.353607 | 0.006054 | 0.1100 px | - |
| **13/30** | 0.000066 | 0.344658 | 0.008218 | 0.1282 px | - |
| **14/30** | 0.000061 | 0.336304 | 0.005031 | 0.1003 px | [Guardado Mejor Modelo] |
| **15/30** | 0.000056 | 0.328887 | 0.012273 | 0.1567 px | - |
| **16/30** | 0.000051 | 0.322169 | 0.005154 | 0.1015 px | - |
| **17/30** | 0.000045 | 0.315615 | 0.011736 | 0.1532 px | - |
| **18/30** | 0.000040 | 0.310125 | 0.011919 | 0.1544 px | - |
| **19/30** | 0.000035 | 0.305043 | 0.003236 | 0.0805 px | [Guardado Mejor Modelo] |
| **20/30** | 0.000030 | 0.300750 | 0.005347 | 0.1034 px | - |
| **21/30** | 0.000026 | 0.296452 | 0.005869 | 0.1083 px | - |
| **22/30** | 0.000021 | 0.293446 | 0.003639 | 0.0853 px | - |
| **23/30** | 0.000017 | 0.290075 | 0.005450 | 0.1044 px | - |
| **24/30** | 0.000014 | 0.287976 | 0.003509 | 0.0838 px | - |
| **25/30** | 0.000010 | 0.285899 | 0.005540 | 0.1053 px | - |
| **26/30** | 0.000008 | 0.284673 | 0.003890 | 0.0882 px | - |
| **27/30** | **0.000005** | **0.283561** | **0.003129** | **0.0791 px** | **[RÉCORD HISTÓRICO GUARDADO]** |
| **28/30** | 0.000003 | 0.282537 | 0.007076 | 0.1190 px | - |
| **29/30** | 0.000002 | 0.282451 | 0.003587 | 0.0847 px | - |
| **30/30** | 0.000001 | 0.282167 | 0.003693 | 0.0859 px | - |

---

## 4. Evaluación Ciega en Test Set Independiente (3,800 Parches Frescos)

Evaluación directa y ciega sobre el conjunto de prueba independiente nunca antes visto (`dataset_compare_fresh.npz`):

| Método / Modelo | Muestras Entrenadas | Error Promedio (px) | Error Mediano (px) | Desviación Estándar (Std Dev) | Reducción Error vs CoG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CoG Tradicional (Analítico)** | N/A | 0.269149 px | 0.213858 px | 0.209033 px | Baseline |
| **SpotNet 5k (Beta 1.0)** | 5,000 | 0.076823 px | 0.063265 px | 0.084513 px | -71.46% |
| **SpotNet 50k (Suave)** | 50,000 | 0.076637 px | 0.068638 px | 0.058687 px | -71.53% |
| **SpotNet 100k Universal** | 100,000 | 0.076759 px | 0.073253 px | 0.029752 px | -71.48% |
| **SpotNet 150k Noll Universal [NUEVO RÉCORD ABSOLUTO]** | **150,000** | **0.067128 px** | **0.062947 px** | **0.028067 px** | **-75.06% (Std: -86.6%)** |

---

## 5. Conclusiones y Logros Clave

1. **Récord Absoluto de Precisión Global:**
   - El Error Euclidiano Promedio bajó por primera vez de la barrera de los 0.07 px, alcanzando **`0.067128 píxeles`** (una **reducción del 75.06%** frente a los 0.269149 px de CoG).
2. **Máxima Estabilidad de la Red ($\text{Std Dev} = 0.028067\text{ px}$):**
   - La dispersión se redujo en un **86.6%** frente a CoG, confirmando que la incorporación de la varianza formal de Noll $(n+1)^{-11/6}$ erradicó los fallos en frentes de onda con astigmatismos y comas severos.
3. **Superación Rotunda de CoG:**
   - SpotNet 150k es **4.01 veces más preciso** y **7.45 veces más estable** que el método analítico tradicional.
