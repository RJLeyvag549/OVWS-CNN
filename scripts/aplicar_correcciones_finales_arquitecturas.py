"""
scripts/aplicar_correcciones_finales_arquitecturas.py

Aplica las correcciones finales y definitivas:
1. En SpotNet (arquitectura_spotnet_5C_3d_definitiva.png):
   - Cambia el título de "SpotNet-5C (Regresor Subpíxel Local)" a:
     "SpotNet (Regresor Subpíxel Local)"
   - Elimina el sufijo '-5C' para máxima coherencia con las diapositivas.

2. En PatchNet (arquitectura_patchnet_3d_definitiva.png):
   - Limpia el texto inferior duplicado que decía "Densa(256) + LeakyReLU" debajo de la columna azul.
   - Deja únicamente y centrado debajo de la barra gris el texto limpio:
     "Aplanado (Flatten): 4096"
"""

import os
import cv2
import numpy as np

def corregir_spotnet(path_in, path_out):
    img = cv2.imread(path_in)
    
    # 1. El título está en y in [15, 60], x in [380, 990]
    # Limpiamos con fondo blanco (#FFFFFF) la zona del título
    img[15:65, 360:1010] = 255
    
    # Escribimos el título corregido exactamente con la misma tipografía y grosor
    # "SpotNet (Regresor Subpíxel Local)"
    # En OpenCV usamos FONT_HERSHEY_DUPLEX o FONT_HERSHEY_SIMPLEX con antialiasing
    # Para que quede tipográficamente idéntico, podemos renderizarlo con PIL o matplotlib con DejaVu Sans / Arial
    from PIL import Image, ImageDraw, ImageFont
    
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # Intentar cargar Arial o fuente sans-serif limpia de Windows
    font_path = "C:/Windows/Fonts/arialbd.ttf"
    if not os.path.exists(font_path):
        font_path = "C:/Windows/Fonts/calibrib.ttf"
        
    font_title = ImageFont.truetype(font_path, 28)
    
    # Calcular ancho para centrarlo exactamente en el mismo centro (x ~ 685)
    texto_titulo = "SpotNet (Regresor Subpíxel Local)"
    bbox = draw.textbbox((0, 0), texto_titulo, font=font_title)
    text_w = bbox[2] - bbox[0]
    
    center_x = 688
    pos_x = center_x - text_w // 2
    pos_y = 22
    
    # Color del título original: negro suave (#1A1A1A)
    draw.text((pos_x, pos_y), texto_titulo, fill=(26, 26, 26), font=font_title)
    
    res = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path_out, res)
    print(f"SpotNet corregido guardado en: {path_out}")


def corregir_patchnet(path_in, path_out):
    img = cv2.imread(path_in)
    
    # 2. En PatchNet, abajo a la derecha de la barra gris:
    # La zona con el texto duplicado/mezclado está en y in [630, 720], x in [940, 1180]
    # La limpiamos con blanco puro
    img[630:725, 940:1190] = 255
    
    # Re-escribimos de forma limpia, nítida y perfectamente alineada:
    # "Aplanado\n(Flatten):\n4096" debajo de la barra gris (x ~ 988)
    from PIL import Image, ImageDraw, ImageFont
    
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    font_path = "C:/Windows/Fonts/arial.ttf"
    if not os.path.exists(font_path):
        font_path = "C:/Windows/Fonts/calibri.ttf"
        
    font_sub = ImageFont.truetype(font_path, 15)
    
    # Texto debajo de la barra gris (columna en x ~ 988):
    lines = ["Aplanado", "(Flatten):", "4096"]
    cur_y = 642
    col_center_x = 988
    
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font_sub)
        lw = bbox[2] - bbox[0]
        lx = col_center_x - lw // 2
        draw.text((lx, cur_y), line, fill=(40, 40, 40), font=font_sub)
        cur_y += 18
        
    res = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path_out, res)
    print(f"PatchNet corregido guardado en: {path_out}")


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(base_dir, 'figures')
    
    p_spot = os.path.join(fig_dir, 'arquitectura_spotnet_5C_3d_definitiva.png')
    p_patch = os.path.join(fig_dir, 'arquitectura_patchnet_3d_definitiva.png')
    
    if os.path.exists(p_spot):
        corregir_spotnet(p_spot, p_spot)
    if os.path.exists(p_patch):
        corregir_patchnet(p_patch, p_patch)
