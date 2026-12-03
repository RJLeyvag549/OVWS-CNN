"""
scripts/reducir_anillos_canal_i_in_place.py

Reduce IN-SITU (sin pegar ninguna placa nueva encima) el diámetro de los anillos
de la tarjeta 'Canal I' que está abajo al lado del Canal X:
- Localiza cada uno de los aros en la tarjeta Canal I (y in [470, 660], x in [40, 140]).
- En cada posición (cx, cy), reemplaza el aro grande por un anillo fino del 55% de diámetro.
- NO TOCA para nada la placa superior grande ni ninguna otra parte de la imagen.
"""

import os
import cv2
import numpy as np

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(base_dir, 'figures')
    
    p_img = os.path.join(fig_dir, 'arquitectura_patchnet_3d_definitiva.png')
    img = cv2.imread(p_img)
    
    # Región de la tarjeta Canal I abajo:
    y_start, y_end = 470, 660
    x_start, x_end = 40, 140
    
    crop = img[y_start:y_end, x_start:x_end].copy()
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    
    # Detectar los aros blancos sobre el fondo negro de la tarjeta
    _, thresh = cv2.threshold(gray, 75, 255, cv2.THRESH_BINARY)
    
    # Encontrar los centros de cada aro
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Color de fondo negro natural de la tarjeta
    bg_color = (12, 12, 12)
    
    for c in contours:
        area = cv2.contourArea(c)
        if 20 < area < 800:
            M = cv2.moments(c)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                
                # Medir radio original
                rect = cv2.minAreaRect(c)
                orig_r = max(rect[1]) / 2.0
                
                if 4.0 < orig_r < 18.0:
                    # 1. Borrar el aro viejo rellenando con negro local
                    cv2.circle(crop, (cx, cy), int(orig_r + 2), bg_color, -1)
                    
                    # 2. Dibujar nuevo anillo proporcional al 55% (un poco más de la mitad)
                    new_r = max(3, int(orig_r * 0.55))
                    thick = max(1, int(new_r * 0.45))
                    
                    # Anillo brillante exterior
                    cv2.circle(crop, (cx, cy), new_r, (235, 235, 235), thick)
                    # Centro oscuro
                    cv2.circle(crop, (cx, cy), max(1, new_r - thick), bg_color, -1)

    # Suavizado anti-aliasing ligero
    crop = cv2.GaussianBlur(crop, (3, 3), 0)
    
    # Reinsertar exactamente en su lugar en la imagen
    img[y_start:y_end, x_start:x_end] = crop
    
    cv2.imwrite(p_img, img)
    print(f"Anillos de la tarjeta Canal I reducidos in-situ con éxito en: {p_img}")

if __name__ == '__main__':
    main()
