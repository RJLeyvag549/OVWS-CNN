# Reporte Técnico: Análisis de Rango Dinámico y Truncamiento de Parches (64x64 vs 128x128)

**Fecha:** 2026-10-05  
**Autor:** Antigravity AI & Usuario  
**Modelos Analizados:** `spotnet_model_64_150k_noll_universal.pth` (64x64) vs `spotnet_model_v3.pth` (128x128)  
**Condición de Prueba:** Turbulencia Severa / Alta Aberración ($Z_1=0.3\lambda$, $Z_5=1.5\lambda$, $Z_6=0.8\lambda$)

---

## 1. Diagnóstico Visual del Comportamiento en 128x128 px

Al evaluar la galería de parches en resolución 1:1 de $128 \times 128$ px (`comparacion_parches_roi_parte1.png` y `parte2.png`):

1. **Subaperturas Centrales y Moderadas (SubAps 1, 2, 5, 6, 9, 10, 14, 15, 18, 19):**
   - El vórtice completo (la dona de luz íntegra y su singularidad oscura central) queda perfectamente centrado en la ventana.
   - Tanto CoG como SpotNet localizan con precisión el centroide.
2. **Subaperturas Periféricas con Desplazamientos Críticos (SubAps 8 y 12):**
   - El desplazamiento físico supera los **$22.7\text{ píxeles}$**.
   - En $64\times64$ px, el vórtice quedaba cortado a más del 50% (media luna).
   - En $128\times128$ px, **el anillo completo y su núcleo oscuro permanecen visibles al ~90% dentro del marco**.
   - CoG sufre un sesgo severo hacia el lóbulo interior más brillante ($\Delta \approx 12 - 14\text{ px}$ de discrepancia respecto al centro visual).
   - SpotNet predice mucho más cerca del verdadero nulo geométrico del vórtice.

---

## 2. Comparativa Fundamental: Parche de 64x64 vs 128x128 vs 256x256

| Parámetro | Parche 64x64 px (Universal) | Parche 128x128 px (v3.0) | Parche 256x256 px (Hipotético) |
| :--- | :---: | :---: | :---: |
| **Radio de Búsqueda Libre** | $\pm 18\text{ px}$ | $\mathbf{\pm 50\text{ px}}$ | $\pm 114\text{ px}$ |
| **Régimen Óptico Ideal** | Turbulencia Suave / Moderada ($\le 1.0\lambda$) | **Turbulencia Severa / Universal ($\le 3.5\lambda$)** | Aberraciones Extremas ($> 5.0\lambda$) |
| **Resolución Sub-píxel** | **Extrema ($\sim 0.076\text{ px}$)** | **Muy Alta ($\sim 0.131\text{ px}$)** | Menor ($\sim 0.25\text{ px}$) |
| **Riesgo de Truncamiento** | Alto si $\Delta > 18\text{ px}$ | **Muy Bajo ($\le 2$ subaperturas al límite)** | Cero |
| **Riesgo de *Crosstalk* (Solapamiento)** | Nulo | **Nulo (separación entre spots $> 150\text{ px}$)** | **Alto (spots vecinos entran al parche)** |
| **Costo Computacional (FLOPs)** | $1\times$ ($< 0.8\text{ ms}$) | $\sim 4\times$ ($< 2.5\text{ ms}$) | $\sim 16\times$ ($> 10\text{ ms}$) |

---

## 3. ¿Es necesario pasar a un Parche de 256x256?

### **Veredicto: NO se recomienda pasar a 256x256.**

**Razones técnicas:**
1. **Solapamiento de Subaperturas (*Crosstalk*):** Con 19 subaperturas en una grilla hexagonal de Fourier, una ventana de $256\times256$ empezaría a capturar la luz de los spots adyacentes, introduciendo interferencias parásitas en la red neuronal.
2. **Pérdida de Resolución Sub-píxel:** Aumentar a 256 cuadruplica el área vacía negra, diluyendo la sensibilidad de la cuadrícula `CoordConv` y empeorando la precisión decimal en aberraciones suaves.
3. **128x128 es el "Punto Dulce" (*Sweet Spot*):** Cubre hasta desplazamientos de $\pm 50\text{ px}$ sin solapamiento entre haces y manteniendo errores sub-píxel de $\approx 0.1\text{ px}$.

---

## 4. Limitaciones Detectadas en el Modelo Universal de 64x64 (`spotnet_model_64_150k_noll_universal.pth`)

1. **Truncamiento Físico Inevitable:** Al fijar el recorte en $64\times64$ centrado en la referencia teórica $(c_{x\_exp}, c_{y\_exp})$, cualquier inclinación local que desplace el haz más de $18\text{ px}$ mutila el anillo de luz.
2. **Confusión en Extrapolación de Arcos:** Cuando solo entra un arco del anillo (SubAp 8 y 12), la red intenta adivinar el centro virtual exterior; aunque lo hace mucho mejor que CoG, pierde la precisión sub-píxel garantizada de $0.07\text{ px}$.
3. **Desacople en Reconstrucción Modal:** Un error de $\sim 0.8\text{ px}$ en 2 de las 19 subaperturas periféricas contamina la matriz de mínimos cuadrados $A$, aumentando el residuo RMS global de la fase reconstruida.

---

## 5. Próximos Pasos y Recomendaciones

1. **Estandarizar en $128 \times 128$ px para el Modelo de Producción de Turbulencia Severa:**
   - Entrenar una versión masiva de 128px (ej. 50k o 100k frentes de onda) combinando la varianza formal de Noll y `CoordConv`.
2. **Mantener 64x64 px para Óptica Adaptativa Fina:**
   - Para corrección en bucle cerrado (*closed-loop*), donde las aberraciones residuales siempre son $< 0.8\lambda$ ($\Delta < 10\text{ px}$).
