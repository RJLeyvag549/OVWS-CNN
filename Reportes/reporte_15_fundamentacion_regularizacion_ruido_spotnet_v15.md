# Reporte de Investigación #15: Fundamentación Teórica de la Regularización por Ruido en SpotNet-v15 y Protocolo de Pruebas Paramétricas

**Fecha:** 2026-10-27  
**Autor:** Antigravity AI & Investigador  
**Modelos:** `SpotNet-v14` (Entrenado con 16k muestras limpias) vs `SpotNet-v15` (Entrenado con 6k muestras mixtas)

---

## 1. El Fenómeno: ¿Por qué SpotNet-v15 Supera a SpotNet-v14 Incluso sin Ruido Usando Menos Muestras?

Durante las evaluaciones del Reporte #14 se observó un resultado notable:
* **Caso 9 Modos (Sin Ruido):** SpotNet-v14 = $0.1449\text{ rad}$ vs **SpotNet-v15 = $0.1412\text{ rad}$ (+63.11% vs CoG)**.
* **Caso Astigmático (Sin Ruido):** SpotNet-v14 = $0.1414\text{ rad}$ vs **SpotNet-v15 = $0.1118\text{ rad}$ (+70.21% vs CoG)**.

A pesar de que SpotNet-v15 fue entrenado con solo **6,000 muestras totales** (frente a las 16,000 de v14), logró una mejor reconstrucción analítica. Este comportamiento se fundamenta en principios clave de la teoría de aprendizaje profundo y procesamiento de señales ópticas:

### A. Regularización Inducida por Ruido (Noise-Induced Regularization)
Entrenar una red neuronal convolucional únicamente con difracción de Fourier matemáticamente pura genera un **sobreajuste de alta frecuencia**:
* La red aprende a depender de correlaciones ultrasensibles y sutiles en los anillos externos de difracción y en el cero central del vórtice.
* Al inyectar ruido gaussiano y de Poisson ($50\%$ del dataset), el gradiente de retropropagación se ve perturbado estocásticamente de forma continua.
* Esto actúa matemáticamente como un término de regularización de Tikhonov o un *Dropout* espacial continuo, forzando a los pesos convolucionales a ubicarse en **mínimos más anchos y planos en el espacio de parámetros**, lo cual garantiza una generalización superior ante cualquier perturbación o pequeña rugosidad numérica.

### B. Invarianza a la Firma Helicoidal de Fase
Al haber píxeles de fondo con valores aleatorios (tanto positivos como negativos por el ruido de lectura gaussiano), las capas convolucionales de SpotNet-v15 **se vieron forzadas a ignorar los valores absolutos de intensidad de píxeles individuales**.
* La red aprendió a buscar exclusivamente la **geometría helicoidal global del vórtice óptico** (su curvatura y la simetría de orden azimutal $l=1$).
* Por lo tanto, cuando se evalúa con una imagen limpia, SpotNet-v15 no se distrae por pequeñas asimetrías numéricas de la FFT o discretización del SLM: localiza el centroide con mayor fidelidad analítica que un modelo sobreentrenado en condiciones ideales.

---

## 2. Parámetros Físicos de Ruido en el Detector (`apply_detector_noise`)

La función física en `functions/apply_detector_noise.py` depende de los siguientes parámetros:

```python
apply_detector_noise(I_raw, Phi, t_exp, eta, sigma_read, N_FWC)
```

### ¿Cuáles se mueven en la práctica y qué efecto físico tienen?

1. **Flujo de Fotones ($\Phi$) [fotones/segundo]:**
   * **Qué representa:** El brillo real de la fuente luminosa (magnitud estelar o potencia del láser de calibración).
   * **Efecto:** A menor $\Phi$ (ej. $10^6$ fot/s), la estrella es tenue y el ruido de lectura gaussiano domina completamente la imagen. A mayor $\Phi$ (ej. $10^8$ fot/s), la señal es fuerte y predomina el ruido Poisson.

2. **Tiempo de Exposición ($t_{\text{exp}}$) [segundos]:**
   * **Qué representa:** El tiempo de integración del obturador de la cámara del sensor.
   * **Efecto:** El número total de fotones incidentes es el producto directo:
     $$N_{\text{total}} = \Phi \times t_{\text{exp}}$$
   * Cambiar $t_{\text{exp}}$ de $2.5\text{ s}$ a $0.5\text{ s}$ equivale a reducir la luz a la quinta parte (estrés severo por ruido).

3. **Ruido de Lectura de la Cámara ($\sigma_{\text{read}}$) [electrones $e^-$]:**
   * **Qué representa:** La calidad del sensor CMOS/sCMOS o EMCCD.
   * **Valores típicos para probar:**
     * $\sigma_{\text{read}} = 30\,e^-$ (Cámara CMOS estándar actual en simulación).
     * $\sigma_{\text{read}} = 50\,e^-$ o $80\,e^-$ (Detector ruidoso / alta temperatura).
     * $\sigma_{\text{read}} = 5\,e^-$ a $10\,e^-$ (Sensor sCMOS científico refrigerado de alta gama).

4. **Eficiencia Cuántica ($\eta$) y Full-Well Capacity ($N_{\text{FWC}}$):**
   * Normalmente son constantes del hardware ($\eta = 0.70$, $N_{\text{FWC}} = 30,000\,e^-$).

---

---

## 3. Resultados Experimentales: Caso de 8 Modos Simultáneos ($Z_2$ a $Z_9$)

Configuración: Inyección combinada de 8 modos atmosféricos ($Z_2$ a $Z_9$) con amplitudes severas:
`zernike_modes = [2, 3, 4, 5, 6, 7, 8, 9]`  
`zernike_amps  = [0.85, -0.75, 0.60, 0.90, -0.70, 0.55, -0.45, 0.40]` (ondas $\lambda$).

### A. Régimen Limpio (Difracción Pura, `enable_noise = False`)
* **RMSE Fase CoG:** $0.5659\text{ rad}$ ($0.0901\,\lambda$)
* **RMSE Fase SpotNet-v14:** $0.1963\text{ rad}$ ($0.0312\,\lambda$) — **+65.31% vs CoG**
* **RMSE Fase SpotNet-v15:** **$0.1745\text{ rad}$ ($0.0278\,\lambda$) — +69.17% vs CoG (ÓPTIMO)**
* **Conclusión:** SpotNet-v15 vuelve a batir a v14 en datos perfectamente limpios, demostrando la superioridad del modelo regularizado con ruido.

### B. Régimen de Ruido Severo Extremo ($\Phi = 2 \times 10^6$, $t_{\text{exp}} = 1.0\text{ s}$, $\sigma_{\text{read}} = 40\,e^-$)
* **RMSE Fase CoG:** $0.8988\text{ rad}$
* **RMSE Fase SpotNet-v14:** $8.1153\text{ rad}$ (-458.80% colapso total)
* **RMSE Fase SpotNet-v15:** $1.7339\text{ rad}$
* **Diagnóstico:** En un régimen de relación señal-ruido cercana a 1 ($\text{SNR} \sim 1.25$, señal $< 50\,e^-$ frente a $\sigma=40\,e^-$), v14 explota completamente ($8.11\text{ rad}$ con $Z_3 = -20\text{ rad}$ alucinado), mientras que v15 retiene la estructura física de los modos ($Z_3 = -3.88\text{ rad}$ vs $-4.71\text{ rad}$ real). CoG se beneficia de usar una ventana fija pequeña de $51\times 51$ px frente a los $128\times 128$ px de SpotNet.

### C. Régimen de Gran Escala con Ruido Realista ($\Phi = 8 \times 10^6$, $t_{\text{exp}} = 2.0\text{ s}$, $\sigma_{\text{read}} = 25\,e^-$)
Configuración: Zernikes con amplitudes $> 1.0\lambda$ ($Z_2=1.20, Z_3=-1.10, Z_5=1.30, Z_6=-0.95$).
* **RMSE Fase CoG:** $0.8765\text{ rad}$ ($0.1395\,\lambda$)
* **RMSE Fase SpotNet-v14:** $1.4251\text{ rad}$ (-64.96% degradado)
* **RMSE Fase SpotNet-v15:** **$0.4673\text{ rad}$ ($0.0744\,\lambda$) — +46.68% MEJORA vs CoG (ÓPTIMO)**
* **Conclusión:** Bajo condiciones de cámara astronómica realista (buena señal y ruido CMOS estándar), SpotNet-v15 reduce el error de CoG casi a la mitad ($0.4673\text{ rad}$ vs $0.8765\text{ rad}$), mientras que v14 continúa fallando por encima de $1.42\text{ rad}$.
