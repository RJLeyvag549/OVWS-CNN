# REPORTE 22: ANÁLISIS DE LA PARADOJA DE ENTRENAMIENTO (PATCHNET VS VENTANA FIJA), DIAGNÓSTICO DE MODOS PUROS Y HOJA DE RUTA V19 / V20

---

## 1. Respuesta a la Duda Fundamental: ¿Cómo aprende la red si el spot se sale de la ventana?

Para entender por qué el entrenamiento con ventana fija funcionó y por qué el acoplamiento directo con PatchNet falló, debemos analizar la geometría del recorte:

### Caso A: Entrenamiento con Ventana Fija (SpotNet-v15)
1. El sensor tiene una cuadrícula fija de $19$ subaperturas. Cada subapertura tiene un centro nominal $(c_y, c_x)$ y se recorta un parche amplio de $128 \times 128\text{ px}$ alrededor de ese punto fijo.
2. El tamaño de $128 \times 128\text{ px}$ tiene un radio de $64\text{ px}$ desde el centro.
3. Bajo turbulencia moderada o normal, el desplazamiento del spot rara vez supera los $25 - 30\text{ px}$. Por tanto, **el spot casi nunca se sale físicamente del parche de $128 \times 128$**. Se mueve dentro de él, pero permanece adentro.
4. La etiqueta de entrenamiento (*Ground Truth*) es la distancia relativa exacta:
   $$\text{target} = [y_{\text{real}} - r_0, \; x_{\text{real}} - c_0]$$
5. **¿Qué aprendió SpotNet-v15?**
   Aprendió que el anillo del vórtice puede estar en $(64, 64)$ (si no hay aberración) o desplazado en $(45, 80)$, o en $(70, 50)$. Aprendió **invariancia traslacional absoluta**: buscar la morfología del vórtice en cualquier coordenada de la imagen de $128 \times 128$.
6. **¿Por qué v15 funciona tan bien cuando le pones PatchNet en la inferencia?**
   Porque cuando la aberración es gigantesca ($>40\text{ px}$, donde sí se saldría de la ventana fija), PatchNet mueve la ventana y coloca el spot de nuevo dentro de los $128\times 128\text{ px}$. Como la v15 sabe encontrar el spot donde sea que esté dentro del parche, lo mide con precisión milimétrica.

### Caso B: ¿Por qué falló el entrenamiento condicionado a PatchNet (v18)?
1. En la v18, los parches del dataset no se recortaron con coordenadas matemáticas limpias, sino con las predicciones de la red PatchNet.
2. PatchNet tiene un error estocástico residual de $\sim 1\text{ a }2\text{ px}$.
3. Al entrenar SpotNet con parches que siempre venían "pre-centrados imperfectamente", SpotNet intentó aprender dos cosas a la vez:
   * Encontrar el centro del vórtice.
   * Modelar y contrarrestar el sesgo de PatchNet.
4. En una prueba con diferente nivel de ruido o aberración, el error de PatchNet fue ligeramente distinto, y SpotNet "corrigió" hacia donde no debía, provocando una deriva acumulada de $6\text{ rad}$.

---

## 2. Diagnóstico: ¿Por qué la CNN pierde ante CoG cuando se prueba un solo modo Zernike?

* **La causa raíz:** En el generador `generate_dataset_fast.py`, los modos se muestreaban simultáneamente con distribución Gaussiana:
  $$z_{\text{amps}} = \mathcal{N}(0, \text{scale} \cdot \text{decay})$$
  En el **100% de los parches de entrenamiento**, los modos $Z_2, Z_3, Z_4, Z_5, Z_6, Z_7, Z_8, Z_9, Z_{10}$ estaban encendidos a la vez.
* La red aprendió a buscar centros en anillos fuertemente asimétricos por aberración cruzada.
* Cuando el usuario inyecta **un solo modo puro** (por ejemplo solo $Z_4$ Defocus o solo $Z_6$ Astigmatismo):
  * La imagen es perfectamente simétrica.
  * El Centro de Gravedad (CoG) es óptimo e insuperable para figuras simétricas.
  * La CNN busca asimetrías que no existen, introduciendo pequeños acoplamientos espurios en modos que están apagados.
* **Solución requerida:** **Modal Dropout** en la generación del dataset (forzar que un porcentaje alto de muestras tenga solo 1 o 2 modos encendidos y el resto en $0.0$).

---

## 3. Plan de Acción Metodológico: Generación y Entrenamiento V19 vs V20

Siguiendo la solicitud del usuario, ejecutaremos un protocolo comparativo limpio de dos etapas:

```
[ ETAPA 1: DATASET V19 (Ventana Fija, Estilo v15) ]
  - Recorte nominal fijo (sin PatchNet en el generador).
  - Modal Dropout (35% modos puros, 20% pares, 35% Kolmogorov, 10% planos).
  - Flujo de fotones: Phi in [1e7, 1e9] fot/s.
  - Tiempos de exposición: t_exp in [0.01, 5.0] s.
  - 50% limpio / 50% con ruido CMOS.
  - Entrenamiento de SpotNet-v19.
             │
             ▼
[ EVALUACIÓN COMPARATIVA V19 ]
  - Probar modos puros (Z4 puro, Z6 puro).
  - Probar barrido de exposición (0.01s a 5.0s).
             │
             ▼
[ ETAPA 2: DATASET V20 (Ventana con PatchNet Desacoplado / Jitter) ]
  - Recorte con PatchNet pero con Jitter sintético para evitar sobreajuste.
  - Mismo rango de ruido y Modal Dropout.
  - Entrenamiento de SpotNet-v20 y comparativa final contra v15 y v19.
```

---

## 4. Estado Actual del Sistema y Archivos

* **Modelo Activo Recomendado:** `spotnet_model_v15.pth` (Validado en `sweep_exposure_time.py` superando a CoG por debajo de $2.75\text{ rad}$).
* **Interfaz Gráfica Externa:** Implementada y validada en `C:\Users\rjley\OneDrive\Desktop\codes\ovws-web-gui` con soporte para escala de grises, contraste gamma dinámico del ruido CMOS, selector de modos 1x9 y eliminación de emojis.
* **Siguiente Script a Crear:** `inferencia/generate_dataset_v19.py` con Modal Dropout y rango ampliado de ruido.

