"""
scripts/generar_diagramas_arquitectura.py

Genera diagramas vectoriales limpios, profesionales y rigurosos en español
para las arquitecturas PatchNet y SpotNet-5C (en 300 DPI), listos para diapositivas y tesis.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

# Colores estandarizados de la arquitectura
C_CONV = '#1A1A1A'      # Negro elegante (Conv + BN + LeakyReLU)
C_POOL = '#C0392B'      # Rojo carmesí (MaxPooling K=2)
C_ADAPT = '#E67E22'     # Naranja (AdaptiveAvgPool 4x4)
C_COORD = '#7F8C8D'     # Gris metálico (CoordConv)
C_DENSE = '#2980B9'     # Azul profesional (Dense / Fully Connected)
C_OUT = '#27AE60'       # Verde esmeralda (Salida / Linear Output)
C_BG = '#FFFFFF'


def draw_box(ax, x, y, w, h, color, label_top="", label_bot="", alpha=1.0, edgecolor='black', lw=1.2):
    """Dibuja un bloque con bordes limpios y etiquetas arriba/abajo."""
    rect = FancyBboxPatch(
        (x, y - h/2.0), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=color, edgecolor=edgecolor, linewidth=lw, alpha=alpha, zorder=3
    )
    ax.add_patch(rect)
    if label_top:
        ax.text(x + w/2.0, y + h/2.0 + 0.15, label_top, ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#2C3E50')
    if label_bot:
        ax.text(x + w/2.0, y - h/2.0 - 0.15, label_bot, ha='center', va='top', fontsize=8, color='#34495E')
    return rect


def draw_arrow(ax, x1, y1, x2, y2, color='#555555', lw=1.5):
    """Dibuja una flecha horizontal entre bloques."""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='-|>', mutation_scale=12,
        color=color, linewidth=lw, zorder=4
    )
    ax.add_patch(arrow)


def generar_diagrama_patchnet(save_path):
    fig, ax = plt.subplots(figsize=(15, 6.2), dpi=300)
    ax.set_facecolor(C_BG)
    fig.patch.set_facecolor(C_BG)

    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(-2.6, 3.2)
    ax.axis('off')

    # Título principal
    ax.text(7.5, 2.8, "Arquitectura PatchNet (Pre-tracking Global OVWS)", 
            ha='center', va='center', fontsize=15, fontweight='bold', color='#1A252F')
    ax.text(7.5, 2.45, "Entrada: Zona activa de 19 subaperturas (512×512×1)  $\longrightarrow$  Salida: Desplazamientos $[\Delta y_k, \Delta x_k]_{k=1}^{19}$ (19×2 = 38 salidas)", 
            ha='center', va='center', fontsize=9.5, color='#566573')

    # 1. Entrada
    draw_box(ax, 0.0, 0.0, 0.45, 2.0, '#BDC3C7', label_top="512×512×1\n(Entrada)", label_bot="Pupila\nGlobal")
    draw_arrow(ax, 0.55, 0.0, 0.85, 0.0)

    # 2. CoordConv
    draw_box(ax, 0.9, 0.0, 0.55, 2.0, C_COORD, label_top="512×512×3\n(CoordConv)", label_bot="[I, X, Y]\n[-1, 1]")
    draw_arrow(ax, 1.55, 0.0, 1.85, 0.0)

    # Bloques Convolucionales 1 a 6
    # Conv1: 256x256x32
    draw_box(ax, 1.9, 0.0, 0.45, 1.7, C_CONV, label_top="", label_bot="Conv1\n32 filtros")
    draw_box(ax, 2.4, 0.0, 0.35, 1.7, C_POOL, label_top="256×256×32", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 2.85, 0.0, 3.15, 0.0)

    # Conv2: 128x128x64
    draw_box(ax, 3.2, 0.0, 0.45, 1.45, C_CONV, label_top="", label_bot="Conv2\n64 filtros")
    draw_box(ax, 3.7, 0.0, 0.35, 1.45, C_POOL, label_top="128×128×64", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 4.15, 0.0, 4.45, 0.0)

    # Conv3: 64x64x128
    draw_box(ax, 4.5, 0.0, 0.45, 1.25, C_CONV, label_top="", label_bot="Conv3\n128 fil.")
    draw_box(ax, 5.0, 0.0, 0.35, 1.25, C_POOL, label_top="64×64×128", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 5.45, 0.0, 5.75, 0.0)

    # Conv4: 32x32x192
    draw_box(ax, 5.8, 0.0, 0.45, 1.05, C_CONV, label_top="", label_bot="Conv4\n192 fil.")
    draw_box(ax, 6.3, 0.0, 0.35, 1.05, C_POOL, label_top="32×32×192", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 6.75, 0.0, 7.05, 0.0)

    # Conv5: 16x16x256
    draw_box(ax, 7.1, 0.0, 0.45, 0.85, C_CONV, label_top="", label_bot="Conv5\n256 fil.")
    draw_box(ax, 7.6, 0.0, 0.35, 0.85, C_POOL, label_top="16×16×256", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 8.05, 0.0, 8.35, 0.0)

    # Conv6: 4x4x256 con AdaptiveAvgPool2d((4, 4))
    draw_box(ax, 8.4, 0.0, 0.45, 0.65, C_CONV, label_top="", label_bot="Conv6\n256 fil.")
    draw_box(ax, 8.9, 0.0, 0.45, 0.65, C_ADAPT, label_top="4×4×256", label_bot="Adaptive\nPool(4×4)")
    draw_arrow(ax, 9.45, 0.0, 9.85, 0.0)

    # Aplanado (Flatten)
    ax.text(10.2, 0.0, "Aplanado\n(Flatten)\n$\longrightarrow$\n4096", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2C3E50')
    draw_arrow(ax, 10.7, 0.0, 11.1, 0.0)

    # Regresor Cabeza MLP
    draw_box(ax, 11.2, 0.0, 0.5, 1.4, C_DENSE, label_top="Dense(256)\n+ LeakyReLU", label_bot="Capa Oculta\n(Dropout 0.1)")
    draw_arrow(ax, 11.8, 0.0, 12.2, 0.0)

    draw_box(ax, 12.3, 0.0, 0.5, 0.9, C_OUT, label_top="Dense(38)\n(Salida Lineal)", label_bot="[$\Delta y_k, \Delta x_k$]\n19 Vórtices")
    draw_arrow(ax, 12.9, 0.0, 13.3, 0.0)

    # Explicación de Salida
    ax.text(13.4, 0.0, "Offsets Globales\n$[\Delta y_1, \Delta x_1, \dots, \Delta y_{19}, \Delta x_{19}]$\n\nCentros dinámicos\nrecorte 128×128 px", 
            ha='left', va='center', fontsize=8.5, fontweight='bold', color='#1E8449')

    # Leyenda abajo
    legend_elements = [
        patches.Patch(facecolor=C_CONV, edgecolor='black', label='Conv2D (3×3) + BatchNorm + LeakyReLU(0.1)'),
        patches.Patch(facecolor=C_POOL, edgecolor='black', label='Max Pooling 2D (K=2, stride=2)'),
        patches.Patch(facecolor=C_ADAPT, edgecolor='black', label='Adaptive Avg Pooling ((4, 4))'),
        patches.Patch(facecolor=C_COORD, edgecolor='black', label='CoordConv (Coordenadas X, Y continuas)'),
        patches.Patch(facecolor=C_DENSE, edgecolor='black', label='Capa Densa (Fully Connected)'),
        patches.Patch(facecolor=C_OUT, edgecolor='black', label='Salida de Regresión Lineal')
    ]
    ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Diagrama PatchNet guardado en: {save_path}")


def generar_diagrama_spotnet(save_path):
    fig, ax = plt.subplots(figsize=(15, 6.2), dpi=300)
    ax.set_facecolor(C_BG)
    fig.patch.set_facecolor(C_BG)

    ax.set_xlim(-0.5, 15.0)
    ax.set_ylim(-2.6, 3.2)
    ax.axis('off')

    # Título principal
    ax.text(7.25, 2.8, "Arquitectura SpotNet-5C (Localización Subpíxel Fina)", 
            ha='center', va='center', fontsize=15, fontweight='bold', color='#1A252F')
    ax.text(7.25, 2.45, "Entrada: Parche local de 1 vórtice (128×128×1)  $\longrightarrow$  Salida: Coordenadas subpíxel locales $[y_{\mathrm{local}}, x_{\mathrm{local}}]$", 
            ha='center', va='center', fontsize=9.5, color='#566573')

    # 1. Entrada
    draw_box(ax, 0.0, 0.0, 0.45, 1.8, '#BDC3C7', label_top="128×128×1\n(Entrada)", label_bot="Parche Local\nNativo 1:1")
    draw_arrow(ax, 0.55, 0.0, 0.85, 0.0)

    # 2. CoordConv
    draw_box(ax, 0.9, 0.0, 0.55, 1.8, C_COORD, label_top="128×128×3\n(CoordConv)", label_bot="[I, X, Y]\n[-1, 1]")
    draw_arrow(ax, 1.55, 0.0, 1.85, 0.0)

    # Bloques Convolucionales 1 a 5 (SpotNet-5C)
    # Conv1: 64x64x32
    draw_box(ax, 1.9, 0.0, 0.45, 1.5, C_CONV, label_top="", label_bot="Bloque 1\n32 filtros")
    draw_box(ax, 2.4, 0.0, 0.35, 1.5, C_POOL, label_top="64×64×32", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 2.85, 0.0, 3.15, 0.0)

    # Conv2: 32x32x64
    draw_box(ax, 3.2, 0.0, 0.45, 1.3, C_CONV, label_top="", label_bot="Bloque 2\n64 filtros")
    draw_box(ax, 3.7, 0.0, 0.35, 1.3, C_POOL, label_top="32×32×64", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 4.15, 0.0, 4.45, 0.0)

    # Conv3: 16x16x128
    draw_box(ax, 4.5, 0.0, 0.45, 1.1, C_CONV, label_top="", label_bot="Bloque 3\n128 fil.")
    draw_box(ax, 5.0, 0.0, 0.35, 1.1, C_POOL, label_top="16×16×128", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 5.45, 0.0, 5.75, 0.0)

    # Conv4: 8x8x128
    draw_box(ax, 5.8, 0.0, 0.45, 0.9, C_CONV, label_top="", label_bot="Bloque 4\n128 fil.")
    draw_box(ax, 6.3, 0.0, 0.35, 0.9, C_POOL, label_top="8×8×128", label_bot="MaxPool\n(/2)")
    draw_arrow(ax, 6.75, 0.0, 7.05, 0.0)

    # Conv5: 4x4x128 con AdaptiveAvgPool2d((4, 4))
    draw_box(ax, 7.1, 0.0, 0.45, 0.7, C_CONV, label_top="", label_bot="Bloque 5\n128 fil.")
    draw_box(ax, 7.6, 0.0, 0.45, 0.7, C_ADAPT, label_top="4×4×128", label_bot="Adaptive\nPool(4×4)")
    draw_arrow(ax, 8.15, 0.0, 8.55, 0.0)

    # Aplanado (Flatten)
    ax.text(8.9, 0.0, "Aplanado\n(Flatten)\n$\longrightarrow$\n2048", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2C3E50')
    draw_arrow(ax, 9.4, 0.0, 9.8, 0.0)

    # Regresor Cabeza MLP (2048 -> 128 -> 2)
    draw_box(ax, 9.9, 0.0, 0.5, 1.3, C_DENSE, label_top="Dense(128)\n+ LeakyReLU", label_bot="Capa Oculta\n(Dropout 0.1)")
    draw_arrow(ax, 10.5, 0.0, 10.9, 0.0)

    draw_box(ax, 11.0, 0.0, 0.5, 0.8, C_OUT, label_top="Dense(2)\n(Salida Lineal)", label_bot="[y, x] Local\nSubpíxel")
    draw_arrow(ax, 11.6, 0.0, 12.0, 0.0)

    # Explicación de Salida
    ax.text(12.1, 0.0, "Centroide Subpíxel\n$[y_{\mathrm{local}}, x_{\mathrm{local}}]$\n\nPrecisión:\nRMSE < 0.18 px\n(Inmune a Coma/Ruido)", 
            ha='left', va='center', fontsize=8.5, fontweight='bold', color='#1E8449')

    # Leyenda abajo
    legend_elements = [
        patches.Patch(facecolor=C_CONV, edgecolor='black', label='Conv2D (3×3) + BatchNorm + LeakyReLU(0.1)'),
        patches.Patch(facecolor=C_POOL, edgecolor='black', label='Max Pooling 2D (K=2, stride=2)'),
        patches.Patch(facecolor=C_ADAPT, edgecolor='black', label='Adaptive Avg Pooling ((4, 4))'),
        patches.Patch(facecolor=C_COORD, edgecolor='black', label='CoordConv (Coordenadas X, Y normalizadas [-1, 1])'),
        patches.Patch(facecolor=C_DENSE, edgecolor='black', label='Capa Densa (Fully Connected)'),
        patches.Patch(facecolor=C_OUT, edgecolor='black', label='Salida de Regresión Subpíxel Lineal')
    ]
    ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Diagrama SpotNet-5C guardado en: {save_path}")


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(base_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    p_patch = os.path.join(fig_dir, 'arquitectura_patchnet.png')
    p_spot = os.path.join(fig_dir, 'arquitectura_spotnet_5C.png')

    generar_diagrama_patchnet(p_patch)
    generar_diagrama_spotnet(p_spot)
