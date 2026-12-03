"""
scripts/inyectar_imagenes_reales_en_diagramas_3d.py

Genera las dos figuras 3D definitivas de alta fidelidad:
1. PatchNet (figures/arquitectura_patchnet_3d_definitiva.png):
   - Mantiene el estilo 3D fotorrealista con biseles y perspectiva.
   - Inyecta la imagen optica real con los 19 spots en la placa superior con el angulo exacto.
   - Elimina la etiqueta duplicada 'Densa(256) + LeakyReLU' debajo de la barra azul con inpainting (sin cuadros blancos).
   - Mantiene 'Aplanado (Flatten): 4096' debajo de la barra gris intacto y la leyenda inferior intacta.

2. SpotNet (figures/arquitectura_spotnet_5C_3d_definitiva.png):
   - Mantiene la ilustracion 3D con la placa optica del vortice.
   - Quita el '-5C' del titulo respetando la 't' (x <= 507) y dejando un espaciado limpio de 11 px:
     'SpotNet (Regresor Subpixel Local)'.
"""

import os
import cv2
import numpy as np

def warp_onto_plate(base_img, src_img, corners, padding_factor=0.96):
    center = np.mean(corners, axis=0)
    adjusted = center + (corners - center) * padding_factor
    dst_pts = np.float32([adjusted[0], adjusted[1], adjusted[2], adjusted[3]])
    h_src, w_src = src_img.shape[:2]
    src_pts = np.float32([[0, 0], [w_src - 1, 0], [w_src - 1, h_src - 1], [0, h_src - 1]])
    H, _ = cv2.findHomography(src_pts, dst_pts)
    h_base, w_base = base_img.shape[:2]
    warped = cv2.warpPerspective(src_img, H, (w_base, h_base), flags=cv2.INTER_LANCZOS4)
    mask = np.zeros((h_base, w_base), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    mask_blur = cv2.GaussianBlur(mask, (3, 3), 0)
    alpha = mask_blur.astype(np.float32) / 255.0
    alpha_3 = np.repeat(alpha[:, :, np.newaxis], 3, axis=2)
    return (base_img * (1.0 - alpha_3) + warped * alpha_3).astype(np.uint8)

def procesar_patchnet(base_patch_path, spots19_path, out_path):
    patch_img = cv2.imread(base_patch_path)
    spots19 = cv2.imread(spots19_path)

    # Placa superior con angulo y rotacion exacta
    corners_upper = np.float32([
        [68,  200],  # Top-Left
        [250, 156],  # Top-Right
        [250, 348],  # Bottom-Right
        [68,  390]   # Bottom-Left
    ])
    patch_out = warp_onto_plate(patch_img, spots19, corners_upper, padding_factor=0.96)

    # Inpaint de la etiqueta duplicada 'Densa(256) + LeakyReLU' debajo de la columna azul
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    roi_dup = patch_out[500:550, 1100:1205]
    gray_dup = cv2.cvtColor(roi_dup, cv2.COLOR_BGR2GRAY)
    mask_dup_local = cv2.dilate((gray_dup < 220).astype(np.uint8) * 255, kernel, iterations=1)

    mask_dup = np.zeros(patch_out.shape[:2], dtype=np.uint8)
    mask_dup[500:550, 1100:1205] = mask_dup_local
    patch_out = cv2.inpaint(patch_out, mask_dup, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    cv2.imwrite(out_path, patch_out)
    print(f"PatchNet guardada en: {out_path}")

def procesar_spotnet(base_spot_path, out_path):
    spot_img = cv2.imread(base_spot_path)

    regresor_bloque = spot_img[18:60, 582:985].copy()
    spot_img[18:60, 519:985] = 255
    spot_img[18:60, 529:529 + regresor_bloque.shape[1]] = regresor_bloque

    cv2.imwrite(out_path, spot_img)

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(base_dir, 'figures')

    base_patch = 'C:/Users/rjley/.gemini/antigravity/brain/4f4c181d-f3e4-4982-a6cd-ef52257731a7/arquitectura_patchnet_3d_final_1796018113371.jpg'
    base_spot = 'C:/Users/rjley/.gemini/antigravity/brain/4f4c181d-f3e4-4982-a6cd-ef52257731a7/arquitectura_spotnet_5c_3d_fixed_1796018103259.jpg'
    spots19 = os.path.join(fig_dir, '_real_input_19spots.png')

    out_patch = os.path.join(fig_dir, 'arquitectura_patchnet_3d_definitiva.png')
    out_spot = os.path.join(fig_dir, 'arquitectura_spotnet_5C_3d_definitiva.png')

    procesar_patchnet(base_patch, spots19, out_patch)
    procesar_spotnet(base_spot, out_spot)
