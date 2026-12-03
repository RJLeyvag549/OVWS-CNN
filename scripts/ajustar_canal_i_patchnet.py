"""
scripts/ajustar_canal_i_patchnet.py

Toma la imagen definitiva de PatchNet (donde la placa superior grande YA ESTÁ PERFECTA y NO SE TOCA)
y reemplaza únicamente la cara de la tarjeta 'Canal I (Gris)' de CoordConv
(que tenía los 19 anillos deformados y gigantescos generados por IA)
por los 19 focos de vórtice reales con el tamaño fino y correcto a escala.
"""

import os
import cv2
import numpy as np

def warp_onto_plate(base_img, src_img, corners, padding_factor=0.92):
    center = np.mean(corners, axis=0)
    adjusted = center + (corners - center) * padding_factor
    
    tl = adjusted[0]
    tr = adjusted[1]
    br = adjusted[2]
    bl = adjusted[3]
    
    dst_pts = np.float32([tl, tr, br, bl])
    
    h_src, w_src = src_img.shape[:2]
    src_pts = np.float32([
        [0, 0],
        [w_src - 1, 0],
        [w_src - 1, h_src - 1],
        [0, h_src - 1]
    ])
    
    H, _ = cv2.findHomography(src_pts, dst_pts)
    
    h_base, w_base = base_img.shape[:2]
    warped = cv2.warpPerspective(src_img, H, (w_base, h_base), flags=cv2.INTER_LANCZOS4)
    
    mask = np.zeros((h_base, w_base), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    
    mask_blur = cv2.GaussianBlur(mask, (3, 3), 0)
    alpha = mask_blur.astype(np.float32) / 255.0
    alpha_3 = np.repeat(alpha[:, :, np.newaxis], 3, axis=2)
    
    result = (base_img * (1.0 - alpha_3) + warped * alpha_3).astype(np.uint8)
    return result

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(base_dir, 'figures')
    
    # Imagen actual con la placa superior perfecta
    p_patch_def = os.path.join(fig_dir, 'arquitectura_patchnet_3d_definitiva.png')
    p_19 = os.path.join(fig_dir, '_real_input_19spots.png')
    
    if os.path.exists(p_patch_def) and os.path.exists(p_19):
        img_patch = cv2.imread(p_patch_def)
        spots19 = cv2.imread(p_19)
        
        # Esquinas frontales de la tarjeta 'Canal I' de CoordConv:
        corners_canal_i = np.float32([
            [48,  525],  # Top-Left
            [114, 487],  # Top-Right (inclinada hacia la derecha)
            [114, 665],  # Bottom-Right
            [48,  705]   # Bottom-Left
        ])
        
        # Inyectar los 19 focos reales finos sobre Canal I
        res_patch = warp_onto_plate(img_patch, spots19, corners_canal_i, padding_factor=0.92)
        
        cv2.imwrite(p_patch_def, res_patch)
        print(f"Canal I de PatchNet reemplazado con éxito con anillos pequeños reales en: {p_patch_def}")

if __name__ == '__main__':
    main()
