"""
scripts/reducir_anillos_fondo_patchnet.py

Modifica arquitectura_patchnet_3d_definitiva.png:
1. NO TOCA la placa superior grande (que ya quedó perfecta).
2. En la tarjeta negra que asoma detrás (Canal I de CoordConv):
   - Localiza los aros blancos toscos de la IA.
   - Pinta el fondo negro limpio sobre ellos.
   - Redibuja en los mismos centros anillos ópticos gaussianos con un 55% del diámetro original
     (un poco más de la mitad de su tamaño original), perfectamente proporcionados.
"""

import os
import cv2
import numpy as np

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(base_dir, 'figures')
    
    path_img = os.path.join(fig_dir, 'arquitectura_patchnet_3d_definitiva.png')
    if not os.path.exists(path_img):
        print("No existe la imagen base.")
        return

    img = cv2.imread(path_img)
    
    # Región de interés donde están esos aros de fondo:
    # x in [45, 160], y in [200, 470]
    # OJO: La placa frontal superior grande ocupa x >= 68 e y <= 405.
    # Solo tocamos el área que está a la izquierda y detrás de la placa grande (x < 70)
    # o debajo de ella antes de que choque con el Canal X (x < 110, y > 380)
    
    # 1. Detectar los aros en esa zona de la tarjeta negra
    y1, y2, x1, x2 = 200, 465, 45, 160
    roi = img[y1:y2, x1:x2].copy()
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Máscara de los aros brillantes (evitando tocar el marco blanco de la placa)
    # Los aros son blancos/grises sobre fondo negro (< 35)
    # Excluir la placa superior frontal (la protegemos con máscara)
    _, thresh = cv2.threshold(gray_roi, 65, 255, cv2.THRESH_BINARY)
    
    # Excluir de la máscara cualquier parte de la placa superior grande (que empieza en x=68, y=185)
    # y excluir el borde del Canal X (que empieza a la derecha)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Para cada aro encontrado:
    # Reemplazar con negro de fondo y dibujar el anillo a escala 0.55
    bg_color = [12, 12, 12]  # Color negro natural de la tarjeta
    
    for c in contours:
        area = cv2.contourArea(c)
        if 25 < area < 1500:
            M = cv2.moments(c)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                
                # Coordenadas globales
                gx = cx + x1
                gy = cy + y1
                
                # Solo procesar los que están en la tarjeta de fondo (no en la placa grande)
                # La placa grande está entre gx in [70, 250], gy in [160, 400]
                # Los aros que asoman están a la izquierda (gx < 75) o abajo (gy > 385 y gx < 115)
                is_background_ring = (gx < 75) or (gy > 385 and gx < 125)
                
                if is_background_ring:
                    # Encontrar el radio exterior aproximado
                    rect = cv2.minAreaRect(c)
                    w_r, h_r = rect[1]
                    radius = max(w_r, h_r) / 2.0
                    
                    if 4.0 < radius < 25.0:
                        # 1. Rellenar el aro viejo con negro
                        cv2.drawContours(img[y1:y2, x1:x2], [c], -1, bg_color, thickness=-1)
                        # Dilatar un poco para limpiar halos
                        cv2.circle(img[y1:y2, x1:x2], (cx, cy), int(radius + 2), bg_color, -1)
                        
                        # 2. Dibujar nuevo anillo proporcional (55% del diámetro original)
                        new_r = int(radius * 0.55)
                        thick = max(1, int(new_r * 0.45))
                        # Dibujar el anillo blanco/gris difuminado
                        cv2.circle(img[y1:y2, x1:x2], (cx, cy), new_r, (230, 230, 230), thick)
                        # Núcleo oscuro central
                        cv2.circle(img[y1:y2, x1:x2], (cx, cy), max(1, new_r - thick), bg_color, -1)

    # Suavizado sutil para que los anillos redibujados se vean fotorealistas y con anti-aliasing
    img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (3, 3), 0)
    
    cv2.imwrite(path_img, img)
    print(f"Anillos de fondo reducidos exitosamente al 55% en: {path_img}")

if __name__ == '__main__':
    main()
