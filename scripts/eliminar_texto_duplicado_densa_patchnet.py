"""
scripts/eliminar_texto_duplicado_densa_patchnet.py

Elimina de forma quirúrgica el texto duplicado "Densa(256) + LeakyReLU"
que estaba ubicado justo debajo de la columna azul en PatchNet:
- La columna azul termina en y = 493.
- El texto duplicado está en y in [510, 580], x in [1070, 1200].
- La leyenda inferior empieza en y >= 720.
- Limpia esa área con blanco puro (#FFFFFF), dejando únicamente el texto superior arriba de la columna azul.
"""

import os
import cv2
import numpy as np

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(base_dir, 'figures')
    path_img = os.path.join(fig_dir, 'arquitectura_patchnet_3d_definitiva.png')
    
    if not os.path.exists(path_img):
        print("No se encuentra la imagen.")
        return
        
    img = cv2.imread(path_img)
    
    # La columna azul termina en y = 493
    # La sombra tenue de la base termina en y ~ 505
    # El texto duplicado está entre y = 510 y y = 580, x entre 1070 y 1205
    # Limpiamos con blanco puro (#FFFFFF) exactamente esa zona:
    img[510:585, 1070:1210] = 255
    
    cv2.imwrite(path_img, img)
    print(f"Texto duplicado 'Densa(256) + LeakyReLU' eliminado con éxito en: {path_img}")

if __name__ == '__main__':
    main()
