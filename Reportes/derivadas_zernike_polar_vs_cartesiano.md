# Comparativa Matemática: Derivadas de Zernike (Polares vs. Cartesianas)

Este documento detalla la diferencia analítica y numérica entre el cálculo de pendientes de frente de onda usando coordenadas polares versus coordenadas cartesianas directas en la función [zernike_noll.py](file:///c:/Users/rjley/OneDrive/Desktop/codes/codes-py/functions/zernike_noll.py).

---

## 1. Contexto y Definición de Variables

Para calcular el desplazamiento de las manchas en un sensor Shack-Hartmann analíticamente, se requiere la pendiente del frente de onda:
- Pendiente en X: `dZ / dx`
- Pendiente en Y: `dZ / dy`

Donde:
- `x, y`: Posición cartesiana del centro de la subapertura (en micrómetros o metros).
- `r = sqrt(x^2 + y^2)`: Distancia radial de la subapertura al origen óptico.
- `R` (o `Rnorm`): Radio físico total de la pupila / apertura circular. **Es una constante fija del sistema, por lo que nunca vale cero ($R > 0$)**.
- `rho = r / R`: Radio normalizado adimensional ($0 \le \rho \le 1$).
- `theta = atan2(y, x)`: Ángulo polar azimutal.

---

## 2. Método 1: Coordenadas Polares con Regla de la Cadena (`zernike_noll_derivatives`)

### Fórmulas Generales
Dado un polinomio expresado en forma polar $Z(\rho, \theta)$, las derivadas cartesianas se obtienen mediante la regla de la cadena:

```text
dZ/dx = (dZ/drho) * (drho/dx) + (dZ/dtheta) * (dtheta/dx)
dZ/dy = (dZ/drho) * (drho/dy) + (dZ/dtheta) * (dtheta/dy)
```

Las derivadas de las coordenadas polares respecto a las cartesianas son:
```text
drho/dx   =  (x / r) / R
drho/dy   =  (y / r) / R
dtheta/dx = -y / (r^2)
dtheta/dy =  x / (r^2)
```

### El Problema de la Singularidad en el Origen ($r = 0$)
En la subapertura central, la posición es exactamente `x = 0, y = 0`, lo que implica:
```text
r = sqrt(0^2 + 0^2) = 0
```
Esto genera divisiones del tipo `0 / 0`:
- `x / r` = `0 / 0` (indefinido)
- `y / (r^2)` = `0 / 0` (indefinido)

Para evitar que Python arrojara un error de ejecución (`ZeroDivisionError`), el código aplicaba un parche numérico artificial:
```python
if r == 0:
    r = 1e-12
```

### ¿Por qué fallaba físicamente con este parche?
Tomemos el modo de aberración **Tip (Z2)**:
- Polinomio: `Z2 = rho * cos(theta)` (físicamente representa una inclinación plana uniforme de toda la pupila).
- Físicamente, un frente de onda inclinado desvía **todos** los haces hacia un lado con la misma pendiente: `dZ/dx = 1 / R`.
- Sin embargo, evaluando con la regla de la cadena numérica en `r = 1e-12`:
  ```text
  dZ/dx = cos(theta) * (0 / (1e-12 * R)) - rho*sin(theta) * (-0 / (1e-12)^2)
  dZ/dx = 0
  ```
- **Resultado:** La derivada daba **0**. La simulación calculaba que la mancha central no se movía en absoluto.

---

## 3. Método 2: Coordenadas Cartesianas Directas (`zernike_noll_derivatives_cartesian`)

### Fórmulas Explícitas (Modos Noll 1 a 10)
En este método se sustituyen previamente las identidades polares:
- `rho * cos(theta) = x / R`
- `rho * sin(theta) = y / R`
- `rho^2 = (x^2 + y^2) / R^2`

Luego se derivan algebraicamente de forma directa con respecto a $x$ e $y$. **No interviene ninguna división por $r$ o $r^2$**, únicamente divisiones por potencias constantes de $R$.

| Modo Noll | Nombre | Expresión Cartesiana $Z(x, y)$ | Derivada en X: `dZ/dx` | Derivada en Y: `dZ/dy` |
| :---: | :--- | :--- | :--- | :--- |
| **Z1** | Pistón | `1.0` | `0` | `0` |
| **Z2** | Tip Y | `y / R` | `0` | `1 / R` |
| **Z3** | Tip X | `x / R` | `1 / R` | `0` |
| **Z4** | Astigmatismo Oblicuo | `(2*x*y) / R^2` | `(2*y) / R^2` | `(2*x) / R^2` |
| **Z5** | Desenfoque (Defocus) | `(2*(x^2 + y^2) - R^2) / R^2` | `(4*x) / R^2` | `(4*y) / R^2` |
| **Z6** | Astigmatismo Vertical | `(x^2 - y^2) / R^2` | `(2*x) / R^2` | `(-2*y) / R^2` |
| **Z7** | Trefoil Y | `(3*(x^2)*y - y^3) / R^3` | `(6*x*y) / R^3` | `(3*x^2 - 3*y^2) / R^3` |
| **Z8** | Coma Y | `(3*(x^2 + y^2) - 2*R^2)*y / R^3` | `(6*x*y) / R^3` | `(3*x^2 + 9*y^2 - 2*R^2) / R^3` |
| **Z9** | Coma X | `(3*(x^2 + y^2) - 2*R^2)*x / R^3` | `(9*x^2 + 3*y^2 - 2*R^2) / R^3` | `(6*x*y) / R^3` |
| **Z10** | Trefoil X | `(x^3 - 3*x*(y^2)) / R^3` | `(3*x^2 - 3*y^2) / R^3` | `(-6*x*y) / R^3` |

### Evaluación en la Subapertura Central ($x = 0, y = 0$)
Sustituyendo $x = 0$ e $y = 0$ en las fórmulas cartesianas directas:
- **Z2 (Tip Y):** `dZ/dy = 1 / R` (exacto, finito, no se anula).
- **Z3 (Tip X):** `dZ/dx = 1 / R` (exacto, finito, no se anula).
- **Z8 (Coma Y):** `dZ/dy = -2 / R` (exacto, no se anula).
- **Z9 (Coma X):** `dZ/dx = -2 / R` (exacto, no se anula).

---

## 4. Problemas que Traía el Cálculo Polar y Cómo se Solucionaron

1. **Inestabilidad numérica e indeterminación en el centro:**
   - *Problema:* El término azimutal $\theta = \arctan(y/x)$ y el radial $\rho = r/R$ tienen una singularidad en el origen óptico. Al aproximar $r \approx 10^{-12}$, el producto de derivadas colapsaba a cero o producía oscilaciones numéricas inestables.
   - *Solución:* Las derivadas analíticas cartesianas son continuas y diferenciables en todo el plano $\mathbb{R}^2$.

2. **Mancha central anclada artificialmente:**
   - *Problema:* En la matriz de interacción modal, la fila correspondiente a la subapertura central para modos como Tip y Tilt quedaba en 0. Esto hacía que el simulador esperara que la mancha central permaneciera inmóvil independientemente de la inclinación del frente de onda (conduciendo a un error de hasta ~8.6 píxeles en dicha mancha).
   - *Solución:* Con derivadas cartesianas, la subapertura central se desplaza de manera exactamente proporcional a la pendiente analítica de cada aberración.

3. **Inconsistencia entre subaperturas:**
   - *Problema:* Las 18 subaperturas periféricas recibían valores correctos (porque $r > 0$), mientras que la subapertura central recibía un valor nulo artificial, introduciendo una discontinuidad artificial en el frente de onda reconstruido.
   - *Solución:* Se garantiza homogeneidad analítica en las 19 subaperturas de la pupila.
