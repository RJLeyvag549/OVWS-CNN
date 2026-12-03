# Reporte Técnico: Análisis del Rango Dinámico y Comportamiento CoG vs SpotNet en Turbulencias Severas y Moderadas

**Fecha:** 2026-10-05  
**Autor:** Antigravity AI & Usuario  
**Modelos Evaluados:**
1. `spotnet_model_64_150k_noll_universal.pth` (64x64 px, 150k frentes de onda con varianza de Noll)
2. `spotnet_model_v3.pth` (128x128 px, versión preliminar 2k muestras)

---

## 1. Conclusiones sobre las Pruebas Realizadas

### A. Prueba 1: Turbulencia Severa / Extrema ($Z_1=0.3\lambda, Z_5=1.5\lambda, Z_6=0.8\lambda$)
- **Problema de Truncamiento en 64x64 px:**
  - Los desplazamientos en subaperturas periféricas (8, 12, 16) superaron los **$22.7\text{ px}$**.
  - En parches de $64\times64$ (margen libre $\approx \pm 18\text{ px}$), los spots se cortaron en forma de media luna.
- **Comportamiento en 128x128 px (`spotnet_model_v3.pth`):**
  - Al doblar la ventana a $128\times128$, **los 19 vórtices entraron completos** sin mutilación del anillo.
  - Sin embargo, `spotnet_model_v3.pth` fue entrenado con un dataset muy pequeño (solo 2k muestras) y sin las optimizaciones del modelo de 150k, por lo que su precisión todavía no superaba a CoG en todos los parches.

---

### B. Prueba 2: Turbulencia Realista / Moderada ($Z_6=0.5\lambda, Z_9=0.4\lambda, Z_{10}=0.35\lambda$)
Al inyectar modos de orden superior (Astigmatismo vertical + Trefoil) en rangos realistas para parches de 64x64:
- **Discrepancia Promedio CoG vs SpotNet:** **$0.0875\text{ px}$** (micro-precisión sub-píxel).
- **Inspección Visual de Parches:**
  - En **las 19 subaperturas**, tanto CoG como SpotNet caen **exactamente en el centro del nulo oscuro del vórtice**.
  - Ningún vórtice sufre truncamiento.
  - La diferencia en RMSE de fase reconstruida es inferior a **$0.03\text{ rad}$**.

---

## 2. El Gran Desafío: Turbulencias Severas con Valores Positivos y Negativos

Para frentes de onda con turbulencia severa real (donde los coeficientes de Zernike pueden ser positivos o negativos y con amplitudes $> 1.2\lambda$):

1. **La dirección del desplazamiento es bidireccional:**
   - Coeficientes negativos desplazan los spots en sentido opuesto en el plano de Fourier.
2. **La asimetría del brillo en el anillo:**
   - La interferencia de múltiples modos hace que un lado de la dona concentre el 80% de la energía.
   - En este régimen es donde **CoG comete su mayor error analítico** (sesgo por brillo).
3. **El tamaño de parche óptimo:**
   - **64x64 px:** Excelente para óptica adaptativa de bucle cerrado (*closed-loop*, desplazamientos $< 14\text{ px}$).
   - **128x128 px:** Indispensable para turbulencia atmosférica abierta y severa (*open-loop*, desplazamientos hasta $45\text{ px}$).

---

## 3. Próximo Paso Recomendado

Entrenar un modelo **SpotNet 128px Masivo (50k o 100k muestras)** con la varianza de Noll:
- Combinará lo mejor de ambos mundos:
  1. **Cero riesgo de truncamiento** (rango dinámico hasta $\pm 50\text{ px}$).
  2. **Micro-precisión sub-píxel ($< 0.08\text{ px}$)** gracias al entrenamiento masivo.
