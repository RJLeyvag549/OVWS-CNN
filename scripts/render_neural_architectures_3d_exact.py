"""
scripts/render_neural_architectures_3d_exact.py

Genera diagramas isométricos 3D puros con matplotlib:
- Proyección isométrica real con caras frontal, superior y lateral biseladas e iluminadas.
- Incrusta la imagen óptica REAL generada por el sensor (vórtice individual o 19 focos) en la placa de entrada.
- Sin sombras sucias en el suelo (fondo blanco puro #FFFFFF).
- Texto nítido vectorial en español con dimensiones 100% exactas al código PyTorch.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# Configuración de estilo global
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']

# Colores con gradientes e iluminación simulada (Frontal, Superior, Lateral)
# Formato: (Face Front, Face Top, Face Right)
PALETTE = {
    'input':    ('#2C3E50', '#34495E', '#1A252F'),   # Placa oscura con imagen
    'coord':    ('#95A5A6', '#BDC3C7', '#7F8C8D'),   # CoordConv gris plateado
    'conv':     ('#1F2421', '#333A35', '#111412'),   # Negro obsidiana elegante (Conv+BN+LeakyReLU)
    'pool':     ('#D92525', '#FF4D4D', '#A81C1C'),   # Rojo carmesí brillante (MaxPool)
    'adapt':    ('#F39C12', '#F8C471', '#D68910'),   # Naranja ámbar (AdaptiveAvgPool)
    'flatten':  ('#7F8C8D', '#BDC3C7', '#626567'),   # Barra gris delgada
    'dense':    ('#2980B9', '#5DADE2', '#1B4F72'),   # Azul zafiro (Capa Densa)
    'output':   ('#27AE60', '#58D68D', '#196F3D'),   # Verde esmeralda (Salida)
}


def draw_isometric_slab(ax, x, y, w, h, d, colors, label_top="", label_bottom=""):
    """
    Dibuja un prisma rectangular isométrico 3D perfecto:
    x, y: posición frontal inferior izquierda
    w: ancho frontal
    h: altura
    d: profundidad en perspectiva isométrica (+dx, +dy)
    colors: tupla (color_frontal, color_superior, color_lateral)
    """
    c_front, c_top, c_right = colors
    
    # Vector de proyección isométrica (inclinación 30 grados)
    dx = d * 0.45
    dy = d * 0.35

    # 1. Cara Frontal
    p_front = np.array([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h]
    ])
    ax.add_patch(Polygon(p_front, closed=True, facecolor=c_front, edgecolor='#111111', linewidth=1.1, zorder=4))

    # 2. Cara Superior (Top)
    p_top = np.array([
        [x, y + h],
        [x + w, y + h],
        [x + w + dx, y + h + dy],
        [x + dx, y + h + dy]
    ])
    ax.add_patch(Polygon(p_top, closed=True, facecolor=c_top, edgecolor='#111111', linewidth=1.0, zorder=5))

    # 3. Cara Lateral Derecha (Right)
    p_right = np.array([
        [x + w, y],
        [x + w + dx, y + dy],
        [x + w + dx, y + h + dy],
        [x + w, y + h]
    ])
    ax.add_patch(Polygon(p_right, closed=True, facecolor=c_right, edgecolor='#111111', linewidth=1.0, zorder=4))

    # Etiquetas
    if label_top:
        ax.text(x + w/2.0 + dx*0.5, y + h + dy + 0.16, label_top, ha='center', va='bottom', fontsize=8.2, fontweight='bold', color='#1A252F', zorder=6)
    if label_bottom:
        ax.text(x + w/2.0, y - 0.22, label_bottom, ha='center', va='top', fontsize=7.8, color='#34495E', zorder=6)


def draw_arrow(ax, x1, y1, x2, y2, color='#2C3E50'):
    """Flecha horizontal de flujo."""
    ax.annotate(
        '', xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=11),
        zorder=7
    )


def generar_arquitectura_spotnet_3d(output_path, img_vortex_path):
    fig, ax = plt.subplots(figsize=(15.5, 6.2), dpi=300)
    ax.set_facecolor('#FFFFFF')
    fig.patch.set_facecolor('#FFFFFF')

    ax.set_xlim(-0.8, 16.2)
    ax.set_ylim(-2.2, 3.6)
    ax.axis('off')

    # Título y Llaves Superiores
    ax.text(7.7, 3.25, "Arquitectura SpotNet (Localización Subpíxel Fina)", ha='center', va='center', fontsize=14.5, fontweight='bold', color='#1A252F')
    ax.text(7.7, 2.95, "Entrada: Parche local nativo (128×128×1)  $\longrightarrow$  Salida: Coordenadas subpíxel locales $[y_{\mathrm{local}}, x_{\mathrm{local}}]$", ha='center', va='center', fontsize=9.2, color='#566573')

    # Llaves de sección
    ax.plot([2.1, 8.8], [2.7, 2.7], color='#2C3E50', lw=1.5)
    ax.plot([2.1, 2.1], [2.6, 2.7], color='#2C3E50', lw=1.5)
    ax.plot([8.8, 8.8], [2.6, 2.7], color='#2C3E50', lw=1.5)
    ax.text(5.45, 2.8, "Bloques Convolucionales (1–5)", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1A252F')

    ax.plot([10.5, 14.2], [2.7, 2.7], color='#2C3E50', lw=1.5)
    ax.plot([10.5, 10.5], [2.6, 2.7], color='#2C3E50', lw=1.5)
    ax.plot([14.2, 14.2], [2.6, 2.7], color='#2C3E50', lw=1.5)
    ax.text(12.35, 2.8, "Cabeza de Regresión", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1A252F')

    # 1. Placa de Entrada 3D con imagen REAL del vórtice
    x_in, y_in, w_in, h_in, d_in = -0.5, -0.6, 1.4, 2.0, 0.5
    draw_isometric_slab(ax, x_in, y_in, w_in, h_in, d_in, PALETTE['input'], label_top="128×128×1\n(Entrada)", label_bottom="Parche Local\nNativo 1:1")
    
    # Incrustar vórtice óptico real
    if os.path.exists(img_vortex_path):
        vortex_img = plt.imread(img_vortex_path)
        imagebox = OffsetImage(vortex_img, zoom=0.55, cmap='gray')
        ab = AnnotationBbox(imagebox, (x_in + w_in*0.5 + 0.1, y_in + h_in*0.5 + 0.1), frameon=False, zorder=6)
        ax.add_artist(ab)

    draw_arrow(ax, 1.15, 0.45, 1.45, 0.45)

    # 2. CoordConv
    draw_isometric_slab(ax, 1.45, -0.6, 0.35, 2.0, 0.45, PALETTE['coord'], label_top="128×128×3\n(CoordConv)", label_bottom="[I, X, Y]\n[-1, 1]")
    draw_arrow(ax, 2.0, 0.45, 2.3, 0.45)

    # Bloque 1: Conv(32) + MaxPool (64x64x32)
    draw_isometric_slab(ax, 2.3, -0.5, 0.28, 1.7, 0.35, PALETTE['conv'], label_bottom="Conv1\n(32)")
    draw_isometric_slab(ax, 2.65, -0.5, 0.35, 1.7, 0.35, PALETTE['pool'], label_top="64×64×32", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 3.2, 0.4, 3.5, 0.4)

    # Bloque 2: Conv(64) + MaxPool (32x32x64)
    draw_isometric_slab(ax, 3.5, -0.4, 0.28, 1.45, 0.35, PALETTE['conv'], label_bottom="Conv2\n(64)")
    draw_isometric_slab(ax, 3.85, -0.4, 0.35, 1.45, 0.35, PALETTE['pool'], label_top="32×32×64", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 4.4, 0.35, 4.7, 0.35)

    # Bloque 3: Conv(128) + MaxPool (16x16x128)
    draw_isometric_slab(ax, 4.7, -0.3, 0.28, 1.2, 0.35, PALETTE['conv'], label_bottom="Conv3\n(128)")
    draw_isometric_slab(ax, 5.05, -0.3, 0.45, 1.2, 0.35, PALETTE['pool'], label_top="16×16×128", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 5.7, 0.3, 6.0, 0.3)

    # Bloque 4: Conv(128) + MaxPool (8x8x128)
    draw_isometric_slab(ax, 6.0, -0.2, 0.28, 0.95, 0.35, PALETTE['conv'], label_bottom="Conv4\n(128)")
    draw_isometric_slab(ax, 6.35, -0.2, 0.45, 0.95, 0.35, PALETTE['pool'], label_top="8×8×128", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 7.0, 0.28, 7.3, 0.28)

    # Bloque 5: Conv(128) + AdaptiveAvgPool((4, 4))
    draw_isometric_slab(ax, 7.3, -0.1, 0.28, 0.75, 0.35, PALETTE['conv'], label_bottom="Conv5\n(128)")
    draw_isometric_slab(ax, 7.65, -0.1, 0.55, 0.75, 0.35, PALETTE['adapt'], label_top="4×4×128", label_bottom="Adaptive\nPool (4×4)")
    draw_arrow(ax, 8.4, 0.25, 8.8, 0.25)

    # Flatten
    ax.text(9.2, 0.25, "Aplanado\n(Flatten)\n$\longrightarrow$\n2048", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2C3E50')
    draw_arrow(ax, 9.7, 0.25, 10.1, 0.25)

    # Capa Densa (128)
    draw_isometric_slab(ax, 10.2, -0.35, 0.35, 1.35, 0.35, PALETTE['dense'], label_top="Densa (128)\n+ LeakyReLU", label_bottom="Capa Oculta\n(Dropout 0.1)")
    draw_arrow(ax, 10.85, 0.3, 11.25, 0.3)

    # Capa Lineal (2)
    draw_isometric_slab(ax, 11.35, -0.15, 0.35, 0.85, 0.35, PALETTE['output'], label_top="Densa (2)\n(Salida)", label_bottom="Regresión\nLineal")
    draw_arrow(ax, 11.95, 0.25, 12.35, 0.25)

    # Texto final de salida
    ax.text(12.5, 0.35, "Centroide Subpíxel\n$[y_{\mathrm{local}}, x_{\mathrm{local}}]$\n\nPrecisión:\nRMSE < 0.18 px\n(Inmune a Coma/Ruido)", 
            ha='left', va='center', fontsize=9.2, fontweight='bold', color='#1E8449')

    # Leyenda abajo
    legend_patches = [
        Polygon([[0,0]], facecolor=PALETTE['conv'][0], edgecolor='black', label='Conv2D (3×3) + BatchNorm + LeakyReLU(0.1)'),
        Polygon([[0,0]], facecolor=PALETTE['pool'][0], edgecolor='black', label='Max Pooling 2D (K=2, stride=2)'),
        Polygon([[0,0]], facecolor=PALETTE['adapt'][0], edgecolor='black', label='Adaptive Average Pooling ((4, 4))'),
        Polygon([[0,0]], facecolor=PALETTE['coord'][0], edgecolor='black', label='CoordConv (Cuadrículas X, Y en [-1, 1])'),
        Polygon([[0,0]], facecolor=PALETTE['dense'][0], edgecolor='black', label='Capa Densa Oculta (Fully Connected)'),
        Polygon([[0,0]], facecolor=PALETTE['output'][0], edgecolor='black', label='Salida de Regresión Subpíxel Lineal')
    ]
    ax.legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=True, fontsize=8.6)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"SpotNet-5C 3D nítido guardado en: {output_path}")


def generar_arquitectura_patchnet_3d(output_path, img_19spots_path):
    fig, ax = plt.subplots(figsize=(16.5, 6.2), dpi=300)
    ax.set_facecolor('#FFFFFF')
    fig.patch.set_facecolor('#FFFFFF')

    ax.set_xlim(-0.8, 17.2)
    ax.set_ylim(-2.2, 3.6)
    ax.axis('off')

    # Título y Llaves Superiores
    ax.text(8.2, 3.25, "Arquitectura PatchNet (Pre-tracking Global de 19 Subaperturas)", ha='center', va='center', fontsize=14.5, fontweight='bold', color='#1A252F')
    ax.text(8.2, 2.95, "Entrada: Pupila activa global (512×512×1)  $\longrightarrow$  Salida: Desplazamientos $[\Delta y_k, \Delta x_k]_{k=1}^{19}$ (19×2 = 38 salidas)", ha='center', va='center', fontsize=9.2, color='#566573')

    # Llaves de sección
    ax.plot([2.1, 9.8], [2.7, 2.7], color='#2C3E50', lw=1.5)
    ax.plot([2.1, 2.1], [2.6, 2.7], color='#2C3E50', lw=1.5)
    ax.plot([9.8, 9.8], [2.6, 2.7], color='#2C3E50', lw=1.5)
    ax.text(5.95, 2.8, "Bloques Convolucionales (1–6)", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1A252F')

    ax.plot([11.5, 15.2], [2.7, 2.7], color='#2C3E50', lw=1.5)
    ax.plot([11.5, 11.5], [2.6, 2.7], color='#2C3E50', lw=1.5)
    ax.plot([15.2, 15.2], [2.6, 2.7], color='#2C3E50', lw=1.5)
    ax.text(13.35, 2.8, "Cabeza de Regresión", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1A252F')

    # 1. Placa de Entrada 3D con imagen REAL de 19 vórtices
    x_in, y_in, w_in, h_in, d_in = -0.5, -0.6, 1.4, 2.0, 0.5
    draw_isometric_slab(ax, x_in, y_in, w_in, h_in, d_in, PALETTE['input'], label_top="512×512×1\n(Entrada)", label_bottom="Pupila Global\n19 Vórtices")
    
    # Incrustar imagen real de 19 spots
    if os.path.exists(img_19spots_path):
        spots_img = plt.imread(img_19spots_path)
        imagebox = OffsetImage(spots_img, zoom=0.55, cmap='gray')
        ab = AnnotationBbox(imagebox, (x_in + w_in*0.5 + 0.1, y_in + h_in*0.5 + 0.1), frameon=False, zorder=6)
        ax.add_artist(ab)

    draw_arrow(ax, 1.15, 0.45, 1.45, 0.45)

    # 2. CoordConv
    draw_isometric_slab(ax, 1.45, -0.6, 0.35, 2.0, 0.45, PALETTE['coord'], label_top="512×512×3\n(CoordConv)", label_bottom="[I, X, Y]\n[-1, 1]")
    draw_arrow(ax, 2.0, 0.45, 2.3, 0.45)

    # Conv1: 256x256x32
    draw_isometric_slab(ax, 2.3, -0.5, 0.25, 1.8, 0.35, PALETTE['conv'], label_bottom="Conv1\n(32)")
    draw_isometric_slab(ax, 2.6, -0.5, 0.32, 1.8, 0.35, PALETTE['pool'], label_top="256×256×32", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 3.1, 0.4, 3.35, 0.4)

    # Conv2: 128x128x64
    draw_isometric_slab(ax, 3.35, -0.4, 0.25, 1.55, 0.35, PALETTE['conv'], label_bottom="Conv2\n(64)")
    draw_isometric_slab(ax, 3.65, -0.4, 0.32, 1.55, 0.35, PALETTE['pool'], label_top="128×128×64", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 4.15, 0.38, 4.4, 0.38)

    # Conv3: 64x64x128
    draw_isometric_slab(ax, 4.4, -0.3, 0.25, 1.35, 0.35, PALETTE['conv'], label_bottom="Conv3\n(128)")
    draw_isometric_slab(ax, 4.7, -0.3, 0.38, 1.35, 0.35, PALETTE['pool'], label_top="64×64×128", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 5.25, 0.35, 5.5, 0.35)

    # Conv4: 32x32x192
    draw_isometric_slab(ax, 5.5, -0.2, 0.25, 1.15, 0.35, PALETTE['conv'], label_bottom="Conv4\n(192)")
    draw_isometric_slab(ax, 5.8, -0.2, 0.42, 1.15, 0.35, PALETTE['pool'], label_top="32×32×192", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 6.4, 0.32, 6.65, 0.32)

    # Conv5: 16x16x256
    draw_isometric_slab(ax, 6.65, -0.1, 0.25, 0.95, 0.35, PALETTE['conv'], label_bottom="Conv5\n(256)")
    draw_isometric_slab(ax, 6.95, -0.1, 0.48, 0.95, 0.35, PALETTE['pool'], label_top="16×16×256", label_bottom="MaxPool\n(/2)")
    draw_arrow(ax, 7.6, 0.3, 7.85, 0.3)

    # Conv6: 4x4x256 con AdaptiveAvgPool2d((4, 4))
    draw_isometric_slab(ax, 7.85, 0.0, 0.25, 0.75, 0.35, PALETTE['conv'], label_bottom="Conv6\n(256)")
    draw_isometric_slab(ax, 8.15, 0.0, 0.55, 0.75, 0.35, PALETTE['adapt'], label_top="4×4×256", label_bottom="Adaptive\nPool (4×4)")
    draw_arrow(ax, 8.9, 0.3, 9.3, 0.3)

    # Flatten
    ax.text(9.7, 0.3, "Aplanado\n(Flatten)\n$\longrightarrow$\n4096", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2C3E50')
    draw_arrow(ax, 10.2, 0.3, 10.6, 0.3)

    # Capa Densa (256)
    draw_isometric_slab(ax, 10.7, -0.4, 0.35, 1.45, 0.35, PALETTE['dense'], label_top="Densa (256)\n+ LeakyReLU", label_bottom="")
    draw_arrow(ax, 11.35, 0.3, 11.75, 0.3)

    # Capa Lineal (38)
    draw_isometric_slab(ax, 11.85, -0.2, 0.4, 1.0, 0.35, PALETTE['output'], label_top="Densa (38)\n(Salida Lineal)", label_bottom="19 Subaperturas\n(38 Salidas)")
    draw_arrow(ax, 12.5, 0.3, 12.9, 0.3)

    # Texto final de salida
    ax.text(13.1, 0.35, "Offsets Globales\n$[\Delta y_1, \Delta x_1, \dots, \Delta y_{19}, \Delta x_{19}]$\n\nCentros Dinámicos para\nrecortes de 128×128 px\n(Elimina Crosstalk)", 
            ha='left', va='center', fontsize=9.2, fontweight='bold', color='#1E8449')

    # Leyenda abajo
    legend_patches = [
        Polygon([[0,0]], facecolor=PALETTE['conv'][0], edgecolor='black', label='Conv2D (3×3) + BatchNorm + LeakyReLU(0.1)'),
        Polygon([[0,0]], facecolor=PALETTE['pool'][0], edgecolor='black', label='Max Pooling 2D (K=2, stride=2)'),
        Polygon([[0,0]], facecolor=PALETTE['adapt'][0], edgecolor='black', label='Adaptive Average Pooling ((4, 4))'),
        Polygon([[0,0]], facecolor=PALETTE['coord'][0], edgecolor='black', label='CoordConv (Cuadrículas X, Y en [-1, 1])'),
        Polygon([[0,0]], facecolor=PALETTE['dense'][0], edgecolor='black', label='Capa Densa Oculta (Fully Connected)'),
        Polygon([[0,0]], facecolor=PALETTE['output'][0], edgecolor='black', label='Salida de Regresión Global Lineal')
    ]
    ax.legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=True, fontsize=8.6)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"PatchNet 3D nítido guardado en: {output_path}")


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(base_dir, 'figures')

    img_19 = os.path.join(fig_dir, '_real_input_19spots.png')
    img_1 = os.path.join(fig_dir, '_real_input_single_vortex.png')

    out_spot = os.path.join(fig_dir, 'arquitectura_spotnet_5C_3d_pro.png')
    out_patch = os.path.join(fig_dir, 'arquitectura_patchnet_3d_pro.png')

    generar_arquitectura_spotnet_3d(out_spot, img_1)
    generar_arquitectura_patchnet_3d(out_patch, img_19)
