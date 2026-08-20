"""
Animação didática: geometria de uma fotografia aérea para fins de fotogrametria.

Mostra, em vista lateral (perfil 2D) que depois rotaciona para perspectiva 3D,
a geometria fundamental de uma fotografia aérea — o princípio da colinearidade.

Elementos:
  • Centro de Projeção (CP) — ponto nodal da lente
  • Plano da Imagem (positivo equivalente) — entre CP e terreno
  • Plano do Terreno — superfície com pontos de interesse (A, B, C)
  • Raios de colinearidade — retas terreno → CP → imagem
  • Distância focal (f) e Altura de voo (H)
  • Ponto Principal (PP) e Nadir
  • Escala da foto: E = f / H
  • Deslocamento devido ao relevo

Sequência:
  1) Cenário: terreno e pontos A, B, C;
  2) Câmera: CP e eixo óptico;
  3) Plano da imagem (positivo) com PP;
  4) Raios de colinearidade (um a um);
  5) Rótulos: f, H, nadir;
  6) Painel: escala da foto;
  7) Efeito do relevo: ponto C se eleva → deslocamento na imagem;
  8) Rotação suave: vista lateral 2D → perspectiva 3D;
  9) Resumo final: equações de colinearidade.

Requer o binário `ffmpeg` no PATH: exporta .mp4 e gera .gif via paleta otimizada.
"""

import math

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUTPUT_BASENAME = "geometria_fotogrametrica"

# ---------------------------------------------------------------------------
# Parâmetros globais de tempo (ajuste livremente para sintonizar o ritmo)
# ---------------------------------------------------------------------------
FPS = 20                          # quadros por segundo
DUR_CENARIO        = 1.5          # terreno + pontos surgem
DUR_CAMERA         = 1.5          # CP + eixo óptico
DUR_PLANO_IMG      = 1.5          # plano da imagem positivo
DUR_RAIOS          = 3.0          # raios de colinearidade (1 s cada)
DUR_ROTULOS        = 2.5          # rótulos f, H, nadir
DUR_ESCALA         = 3.0          # painel escala da foto
DUR_RELEVO_SUBIDA  = 1.5          # ponto C sobe
DUR_RELEVO_HOLD    = 2.5          # rótulo do deslocamento
DUR_PAUSA_ROT      = 1.5          # pausa antes da rotação
DUR_ROTACAO        = 3.5          # transição 2D → 3D
DUR_RESUMO         = 4.5          # resumo final em 3D

# ---------------------------------------------------------------------------
# Parâmetros geométricos (unidades arbitrárias, exageradas para visualização)
# ---------------------------------------------------------------------------
H_VOO  = 10.0                    # altura de voo
FOCAL  = 3.0                     # distância focal (exagerada)
Z_IMG  = H_VOO - FOCAL           # altura do plano da imagem (positivo)

# Pontos no terreno (nome, X, Y, Z)
PONTOS_TERRENO = [
    ("A", -4.0, -2.5, 0.0),
    ("B",  2.0,  3.0, 0.0),
    ("C",  5.5, -1.0, 0.0),
]

# Centro de projeção
CP = np.array([0.0, 0.0, H_VOO])

# Elevação do ponto C para demonstrar deslocamento por relevo
C_ELEV_Z = 2.5

# Semi-extensão do plano da imagem (para visualização)
IMG_HALF_X = 2.5
IMG_HALF_Y = 1.5

# Semi-extensão do plano do terreno
GND_X_MIN, GND_X_MAX = -6.5, 7.5
GND_Y_MIN, GND_Y_MAX = -4.5, 5.0

# ---------------------------------------------------------------------------
# Paleta de cores
# ---------------------------------------------------------------------------
COR_TERRENO_FILL   = "#D4C5A9"
COR_TERRENO_BORDA  = "#8B7355"
COR_PONTOS         = ["#C0392B", "#27AE60", "#8E44AD"]    # A, B, C
COR_PONTOS_IMG     = ["#E74C3C", "#2ECC71", "#9B59B6"]    # a', b', c'
COR_CAMERA         = "#1F6FEB"
COR_FRUSTUM        = "#1F6FEB"
COR_PLANO_IMG      = "#FF8C00"
COR_PLANO_IMG_FILL = "#FFF0D6"
COR_RAIOS          = "#555555"
COR_EIXO_OPTICO    = "#1A1A1A"
COR_COTA_F         = "#0B7285"
COR_COTA_H         = "#B7241F"
COR_NADIR          = "#E67E22"
COR_PP             = "#2980B9"
COR_RELEVO_GHOST   = "#BDC3C7"
COR_DESLOC         = "#E74C3C"
COR_TEXTO          = "#1A1A1A"
COR_PAINEL_BORDA   = "#333333"
COR_RELEVO_LINHA   = "#8E44AD"

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------------------
# Geometria
# ---------------------------------------------------------------------------
def ponto_imagem(Xt, Yt, Zt=0.0):
    """Coordenadas do ponto na imagem (plano positivo equivalente)."""
    denom = H_VOO - Zt
    xi = FOCAL * Xt / denom
    yi = FOCAL * Yt / denom
    return np.array([xi, yi, Z_IMG])


def _ease(frac):
    """Ease-in-out cúbico para transições suaves."""
    frac = max(0.0, min(1.0, frac))
    if frac < 0.5:
        return 4 * frac * frac * frac
    return 1.0 - (-2 * frac + 2) ** 3 / 2


def _clamp01(v):
    return max(0.0, min(1.0, v))


# ---------------------------------------------------------------------------
# Escala de tempo da animação (calculada a partir dos parâmetros acima)
# ---------------------------------------------------------------------------
t_cenario_fim = DUR_CENARIO

t_camera_ini  = t_cenario_fim
t_camera_fim  = t_camera_ini + DUR_CAMERA

t_plano_ini   = t_camera_fim
t_plano_fim   = t_plano_ini + DUR_PLANO_IMG

t_raios_ini   = t_plano_fim
DUR_POR_RAIO  = DUR_RAIOS / len(PONTOS_TERRENO)
t_raio        = [t_raios_ini + i * DUR_POR_RAIO for i in range(len(PONTOS_TERRENO))]
t_raios_fim   = t_raios_ini + DUR_RAIOS

t_rotulos_ini = t_raios_fim
t_rotulos_fim = t_rotulos_ini + DUR_ROTULOS

t_escala_ini  = t_rotulos_fim
t_escala_fim  = t_escala_ini + DUR_ESCALA

t_relevo_ini        = t_escala_fim
t_relevo_subida_fim = t_relevo_ini + DUR_RELEVO_SUBIDA
t_relevo_fim        = t_relevo_subida_fim + DUR_RELEVO_HOLD

t_pausa_ini = t_relevo_fim
t_pausa_fim = t_pausa_ini + DUR_PAUSA_ROT

t_rotacao_ini = t_pausa_fim
t_rotacao_fim = t_rotacao_ini + DUR_ROTACAO

t_resumo_ini = t_rotacao_fim
t_fim        = t_resumo_ini + DUR_RESUMO

TOTAL_FRAMES = int(math.ceil(t_fim * FPS))


# ---------------------------------------------------------------------------
# Ângulos de visão: vista lateral (2D) → perspectiva (3D)
# ---------------------------------------------------------------------------
ELEV_2D, AZIM_2D = 1, -90       # vista lateral (perfil X-Z, padrão fotogramétrico)
ELEV_3D, AZIM_3D = 24, -50      # perspectiva 3D


def view_angles(t):
    """Interpola suavemente os ângulos de visão durante a rotação."""
    if t < t_rotacao_ini:
        return ELEV_2D, AZIM_2D
    if t >= t_rotacao_fim:
        return ELEV_3D, AZIM_3D
    frac = _ease(_clamp01((t - t_rotacao_ini) / DUR_ROTACAO))
    elev = ELEV_2D + frac * (ELEV_3D - ELEV_2D)
    azim = AZIM_2D + frac * (AZIM_3D - AZIM_2D)
    return elev, azim


def etapa_titulo(t):
    """Título descritivo da etapa atual."""
    if t < t_cenario_fim:
        return "O cenário: pontos de interesse no terreno"
    if t < t_camera_fim:
        return "A câmera: centro de projeção (CP) e eixo óptico"
    if t < t_plano_fim:
        return "Plano da imagem (positivo equivalente)"
    if t < t_raios_fim:
        return "Raios de colinearidade: terreno → CP → imagem"
    if t < t_rotulos_fim:
        return "Distância focal (f), altura de voo (H) e nadir"
    if t < t_escala_fim:
        return "Escala da fotografia: E = f / H"
    if t < t_relevo_fim:
        return "Efeito do relevo: deslocamento radial na imagem"
    if t < t_pausa_fim:
        return "Preparando a vista em perspectiva…"
    if t < t_rotacao_fim:
        return "Rotacionando para perspectiva 3D"
    return "Resumo: equações de colinearidade"


# ---------------------------------------------------------------------------
# Elevação do ponto C (para a etapa de relevo)
# ---------------------------------------------------------------------------
def elev_C(t):
    """Retorna a elevação atual do ponto C (0 → C_ELEV_Z durante a etapa de relevo)."""
    if t < t_relevo_ini:
        return 0.0
    frac = _ease(_clamp01((t - t_relevo_ini) / DUR_RELEVO_SUBIDA))
    return frac * C_ELEV_Z


# ---------------------------------------------------------------------------
# Funções de desenho 3D
# ---------------------------------------------------------------------------
def desenhar_terreno(ax):
    """Plano do terreno (retângulo semitransparente em z = 0)."""
    verts = [(GND_X_MIN, GND_Y_MIN, 0), (GND_X_MAX, GND_Y_MIN, 0),
             (GND_X_MAX, GND_Y_MAX, 0), (GND_X_MIN, GND_Y_MAX, 0)]
    poly = Poly3DCollection([verts], alpha=0.30, facecolor=COR_TERRENO_FILL,
                             edgecolor=COR_TERRENO_BORDA, linewidths=1.2, zorder=1)
    ax.add_collection3d(poly)
    # Rótulo "Terreno" no canto superior esquerdo do terreno
    ax.text(GND_X_MIN + 0.3, GND_Y_MAX - 0.3, 0.15, "Terreno (Z = 0)",
            fontsize=7.5, color=COR_TERRENO_BORDA, style="italic", ha="left", zorder=2)


def desenhar_pontos_terreno(ax, t):
    """Pontos no terreno, surgindo progressivamente durante a etapa do cenário."""
    n = len(PONTOS_TERRENO)
    dt = DUR_CENARIO / (n + 0.5)
    for i, (nome, Xt, Yt, Zt) in enumerate(PONTOS_TERRENO):
        t_aparece = dt * (i + 0.5)
        if t < t_aparece:
            continue
        # Ponto C sobe durante a etapa de relevo
        z_real = elev_C(t) if i == 2 else Zt
        cor = COR_PONTOS[i]
        ax.scatter([Xt], [Yt], [z_real], s=80, color=cor,
                   edgecolors="black", linewidths=0.8, zorder=10, depthshade=False)
        ax.text(Xt, Yt, z_real + 0.5, f"{nome} ({Xt:.0f}, {Yt:.0f})",
                fontsize=8.5, color=cor, fontweight="bold", ha="center", va="bottom", zorder=11)

        # Ghost do ponto C original quando o relevo está ativo
        if i == 2 and z_real > 0.1:
            ax.scatter([Xt], [Yt], [0], s=45, color=COR_RELEVO_GHOST,
                       edgecolors="gray", linewidths=0.5, zorder=5, depthshade=False, alpha=0.5)
            ax.plot([Xt, Xt], [Yt, Yt], [0, z_real], color=COR_RELEVO_LINHA, linewidth=1.0,
                    linestyle=":", zorder=5, alpha=0.7)
            ax.text(Xt + 0.4, Yt, z_real / 2, f"Z={z_real:.1f}",
                    fontsize=7.5, color=COR_RELEVO_LINHA, fontweight="bold", ha="left", va="center", zorder=11)


def desenhar_camera(ax):
    """Centro de projeção (CP) e eixo óptico (linha vertical tracejada)."""
    # Eixo óptico
    ax.plot([0, 0], [0, 0], [0, H_VOO], color=COR_EIXO_OPTICO, linewidth=1.0,
            linestyle="-.", zorder=3, alpha=0.6)

    # CP (marcador losango)
    ax.scatter([CP[0]], [CP[1]], [CP[2]], s=130, color=COR_CAMERA,
               edgecolors="black", linewidths=1.0, zorder=12, marker="D", depthshade=False)
    ax.text(CP[0], CP[1], CP[2] + 0.5, "CP", fontsize=10.5, color=COR_CAMERA,
            fontweight="bold", ha="center", va="bottom", zorder=13)


def desenhar_plano_imagem(ax):
    """Plano da imagem positivo (retângulo semitransparente em z = Z_IMG) e ponto principal."""
    verts = [(-IMG_HALF_X, -IMG_HALF_Y, Z_IMG), (IMG_HALF_X, -IMG_HALF_Y, Z_IMG),
             (IMG_HALF_X,  IMG_HALF_Y, Z_IMG), (-IMG_HALF_X, IMG_HALF_Y, Z_IMG)]
    poly = Poly3DCollection([verts], alpha=0.25, facecolor=COR_PLANO_IMG_FILL,
                             edgecolor=COR_PLANO_IMG, linewidths=1.5, zorder=6)
    ax.add_collection3d(poly)

    # Linhas do frustum (CP → cantos do plano da imagem)
    for v in verts:
        ax.plot([CP[0], v[0]], [CP[1], v[1]], [CP[2], v[2]],
                color=COR_FRUSTUM, linewidth=0.7, alpha=0.25, zorder=4)

    # Ponto principal (PP) — interseção do eixo óptico com o plano da imagem
    ax.scatter([0], [0], [Z_IMG], s=55, color=COR_PP,
               edgecolors="black", linewidths=0.8, zorder=12, depthshade=False)
    ax.text(0, 0, Z_IMG + 0.45, "PP", fontsize=8.5, color=COR_PP,
            fontweight="bold", ha="center", va="bottom", zorder=13)

    # Rótulo do plano (à direita da imagem)
    ax.text(IMG_HALF_X + 0.3, 0, Z_IMG, "plano da imagem (+)",
            fontsize=7.5, color=COR_PLANO_IMG, style="italic", ha="left", va="center", zorder=11)


# Offsets posicionais para rótulos dos pontos na imagem (evita sobreposição)
# (dx, dy, dz, ha, va)
_IMG_LABEL_OFFSETS = [
    (-0.1,  0.0, -0.55, "center", "top"),     # a' — abaixo de Z_IMG
    ( 0.0,  0.0,  0.45, "center", "bottom"),  # b' — acima de Z_IMG
    ( 0.0,  0.0, -0.55, "center", "top"),     # c' — abaixo de Z_IMG
]


def desenhar_raio(ax, i, t):
    """Raio de colinearidade para o ponto i (terreno → CP → imagem)."""
    nome, Xt, Yt, Zt = PONTOS_TERRENO[i]
    z_real = elev_C(t) if i == 2 else Zt
    img = ponto_imagem(Xt, Yt, z_real)
    cor_img = COR_PONTOS_IMG[i]

    # Raio: ponto no terreno → CP (linha tracejada)
    ax.plot([Xt, CP[0]], [Yt, CP[1]], [z_real, CP[2]],
            color=COR_RAIOS, linewidth=1.0, linestyle="--", alpha=0.6, zorder=4)

    # Ponto na imagem
    ax.scatter([img[0]], [img[1]], [img[2]], s=50, color=cor_img,
               edgecolors="black", linewidths=0.6, zorder=12, depthshade=False)
    dx, dy, dz, ha, va = _IMG_LABEL_OFFSETS[i]
    ax.text(img[0] + dx, img[1] + dy, img[2] + dz,
            f"{nome.lower()}'", fontsize=8, color=cor_img, fontweight="bold",
            ha=ha, va=va, zorder=13)


def desenhar_raios(ax, t):
    """Desenha raios de colinearidade progressivamente, incluindo efeito de relevo."""
    for i in range(len(PONTOS_TERRENO)):
        if t < t_raio[i]:
            continue

        # Para o ponto C na etapa de relevo: mostrar raio ghost + deslocamento
        if i == 2 and t >= t_relevo_ini:
            z_c = elev_C(t)
            if z_c > 0.1:
                # Ghost: raio e ponto originais (sem relevo)
                img_orig = ponto_imagem(PONTOS_TERRENO[2][1], PONTOS_TERRENO[2][2], 0.0)
                Xc = PONTOS_TERRENO[2][1]
                Yc = PONTOS_TERRENO[2][2]
                ax.plot([Xc, CP[0]], [Yc, CP[1]], [0, CP[2]],
                        color=COR_RELEVO_GHOST, linewidth=0.8, linestyle=":", alpha=0.4, zorder=3)
                ax.scatter([img_orig[0]], [img_orig[1]], [img_orig[2]], s=30,
                           color=COR_RELEVO_GHOST, edgecolors="gray", linewidths=0.5,
                           zorder=8, depthshade=False, alpha=0.5)

                # Deslocamento na imagem (após a subida completa)
                if t >= t_relevo_subida_fim:
                    img_new = ponto_imagem(Xc, Yc, z_c)
                    ax.plot([img_orig[0], img_new[0]], [img_orig[1], img_new[1]],
                            [Z_IMG, Z_IMG], color=COR_DESLOC, linewidth=2.5, zorder=14)
                    delta_r = math.sqrt((img_new[0] - img_orig[0]) ** 2 +
                                        (img_new[1] - img_orig[1]) ** 2)
                    mid_x = (img_orig[0] + img_new[0]) / 2
                    mid_y = (img_orig[1] + img_new[1]) / 2
                    ax.text(mid_x, mid_y, Z_IMG + 0.45, f"Δr = {delta_r:.2f}",
                            fontsize=7.5, color=COR_DESLOC, fontweight="bold",
                            ha="center", va="bottom", zorder=15)

        desenhar_raio(ax, i, t)


def desenhar_rotulos(ax, t):
    """Rótulos dimensionais: H (altura de voo), f (distância focal), nadir."""
    # Posições X para as cotas
    x_h = -6.2
    x_f = -4.4
    y_dim = 0.0

    # --- H (altura de voo) ---
    ax.plot([x_h, x_h], [y_dim, y_dim], [0, H_VOO],
            color=COR_COTA_H, linewidth=1.8, zorder=6)
    tick = 0.35
    ax.plot([x_h - tick, x_h + tick], [y_dim, y_dim], [0, 0],
            color=COR_COTA_H, linewidth=1.2, zorder=6)
    ax.plot([x_h - tick, x_h + tick], [y_dim, y_dim], [H_VOO, H_VOO],
            color=COR_COTA_H, linewidth=1.2, zorder=6)
    ax.text(x_h - 0.4, y_dim, H_VOO / 2, f"H = {H_VOO:.0f}",
            fontsize=10, color=COR_COTA_H, fontweight="bold",
            ha="right", va="center", zorder=11)

    # --- f (distância focal) ---
    ax.plot([x_f, x_f], [y_dim, y_dim], [Z_IMG, H_VOO],
            color=COR_COTA_F, linewidth=1.8, zorder=6)
    ax.plot([x_f - tick, x_f + tick], [y_dim, y_dim], [Z_IMG, Z_IMG],
            color=COR_COTA_F, linewidth=1.2, zorder=6)
    ax.plot([x_f - tick, x_f + tick], [y_dim, y_dim], [H_VOO, H_VOO],
            color=COR_COTA_F, linewidth=1.2, zorder=6)
    ax.text(x_f - 0.3, y_dim, (Z_IMG + H_VOO) / 2, f"f = {FOCAL:.0f}",
            fontsize=10, color=COR_COTA_F, fontweight="bold",
            ha="right", va="center", zorder=11)

    # --- Nadir ---
    ax.scatter([0], [0], [0], s=70, color=COR_NADIR, marker="^",
               edgecolors="black", linewidths=0.8, zorder=12, depthshade=False)
    ax.text(0, 0, -0.6, "Nadir", fontsize=8.5, color=COR_NADIR,
            fontweight="bold", ha="center", va="top", zorder=13)


def desenhar_painel(ax, texto, x=0.98, y=0.82, fontsize=8.8, ha="right", va="top"):
    """Painel de texto em coordenadas de tela (fixo no céu superior direito)."""
    ax.text2D(x, y, texto, transform=ax.transAxes, ha=ha, va=va,
              fontsize=fontsize, color=COR_TEXTO, family="monospace", zorder=20,
              bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                        edgecolor=COR_PAINEL_BORDA, linewidth=1.0, alpha=0.94))


# ---------------------------------------------------------------------------
# Configuração dos eixos 3D
# ---------------------------------------------------------------------------
def configurar_eixos(ax, elev, azim):
    """Configura limites, vista e estética dos eixos 3D."""
    ax.set_xlim(GND_X_MIN - 1.5, GND_X_MAX + 4.5)
    ax.set_ylim(GND_Y_MIN - 1.0, GND_Y_MAX + 1.0)
    ax.set_zlim(-1.0, H_VOO + 2.0)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1.6, 1.0, 1.2])

    # Ocultar eixos/ticks para um visual limpo
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")

    # Painéis transparentes
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("none")
    ax.yaxis.pane.set_edgecolor("none")
    ax.zaxis.pane.set_edgecolor("none")
    ax.grid(False)


# ---------------------------------------------------------------------------
# Composição de cada frame
# ---------------------------------------------------------------------------
def desenhar_frame(ax, t):
    """Desenha o frame completo no instante t (em segundos)."""
    ax.clear()

    elev, azim = view_angles(t)
    configurar_eixos(ax, elev, azim)

    # Título da etapa posicionado na área superior de ax (abaixo do suptitle)
    ax.text2D(0.5, 0.96, etapa_titulo(t), transform=ax.transAxes,
              ha="center", va="top", fontsize=11.5, fontweight="bold",
              color=COR_TEXTO, zorder=20)

    # --- 1. Terreno ---
    desenhar_terreno(ax)
    desenhar_pontos_terreno(ax, t)

    # --- 2. Câmera ---
    if t >= t_camera_ini:
        desenhar_camera(ax)

    # --- 3. Plano da imagem ---
    if t >= t_plano_ini:
        desenhar_plano_imagem(ax)

    # --- 4. Raios de colinearidade ---
    if t >= t_raios_ini:
        desenhar_raios(ax, t)

    # --- 5. Rótulos (f, H, nadir) ---
    if t >= t_rotulos_ini:
        desenhar_rotulos(ax, t)

    # --- 6. Painel: escala da foto ---
    if t_escala_ini <= t < t_relevo_ini:
        Xt_ex = PONTOS_TERRENO[0][1]   # usando ponto A como exemplo
        xi_ex = FOCAL * Xt_ex / H_VOO
        texto = (
            "Escala da fotografia:\n\n"
            f"  E = f / H = {FOCAL:.0f} / {H_VOO:.0f} = 1:{H_VOO / FOCAL:.1f}\n\n"
            "Relação de semelhança:\n"
            "  x / f  =  X / H\n"
            f"  x = f · X / H\n\n"
            f"Exemplo (ponto A, X = {Xt_ex:.1f}):\n"
            f"  x = {FOCAL:.0f}·({Xt_ex:.1f})/{H_VOO:.0f} = {xi_ex:.2f}"
        )
        desenhar_painel(ax, texto, x=0.98, y=0.82)

    # --- 7. Painel: efeito do relevo ---
    if t_relevo_ini <= t < t_pausa_ini:
        z_c = elev_C(t)
        Xc = PONTOS_TERRENO[2][1]
        Yc = PONTOS_TERRENO[2][2]
        img_orig = ponto_imagem(Xc, Yc, 0.0)
        img_new  = ponto_imagem(Xc, Yc, z_c) if z_c > 0.01 else img_orig
        delta_r  = math.sqrt((img_new[0] - img_orig[0]) ** 2 +
                              (img_new[1] - img_orig[1]) ** 2)
        texto = (
            f"Ponto C se eleva: Z = {z_c:.2f}\n\n"
            f"Sem relevo: x = f·X / H = {img_orig[0]:.3f}\n"
            f"Com relevo: x = f·X / (H−Z) = {img_new[0]:.3f}\n\n"
            f"Deslocamento: Δr = {delta_r:.3f}\n\n"
            "Relevo causa deslocamento radial\n"
            "na imagem, afastando o ponto\n"
            "do centro (nadir / PP)."
        )
        desenhar_painel(ax, texto, x=0.98, y=0.82, fontsize=8.5)

    # --- 8. Pausa antes da rotação ---
    if t_pausa_ini <= t < t_pausa_fim:
        restante = max(0.0, t_pausa_fim - t)
        desenhar_painel(
            ax,
            "Todos os elementos geométricos estão\n"
            "representados em vista lateral (perfil).\n\n"
            "Vamos rotacionar para ver a cena\n"
            "em perspectiva 3D…\n\n"
            f"  rotação em: {restante:.1f}s",
            x=0.98, y=0.82, ha="right", va="top", fontsize=9.5,
        )

    # --- 9. Resumo final (equações de colinearidade) ---
    if t >= t_resumo_ini:
        texto = (
            "Equações de colinearidade\n"
            "(caso vertical, foto nadiral):\n\n"
            "  x = f · (X − X₀) / (H − Z)\n"
            "  y = f · (Y − Y₀) / (H − Z)\n\n"
            "onde:\n"
            "  (x, y)    = coord. na imagem\n"
            "  (X, Y, Z) = coord. no terreno\n"
            "  (X₀, Y₀)  = coord. plani. do CP\n"
            "  H  = altura de voo\n"
            "  f  = distância focal\n\n"
            "Escala: E = f / (H − Z)"
        )
        desenhar_painel(ax, texto, x=0.98, y=0.82, fontsize=8.3)


# ---------------------------------------------------------------------------
# Montagem da animação
# ---------------------------------------------------------------------------
def criar_animacao():
    """Cria figura + animação novas. Evita reaproveitar a mesma figura entre
    exportações com dpi diferentes."""
    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection="3d")
    fig.suptitle("Geometria de uma Fotografia Aérea — Fotogrametria",
                 fontsize=14, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.03)

    def update(frame):
        t = frame / FPS
        desenhar_frame(ax, t)
        return []

    anim = animation.FuncAnimation(fig, update, frames=TOTAL_FRAMES, interval=1000 / FPS)
    return fig, anim


def exportar_gif_via_ffmpeg(mp4_path, gif_path, fps=12, largura=700):
    """Converte o .mp4 (já correto) em .gif via paleta otimizada do ffmpeg.

    Evita usar o PillowWriter do matplotlib diretamente: nesta máquina ele produz
    quadros com um cisalhamento/distorção diagonal (bug de stride no buffer RGBA
    do backend Agg ao gravar GIF quadro a quadro), enquanto o caminho via ffmpeg
    (usado também para o .mp4) renderiza corretamente. Como bônus, a conversão
    por paleta reduz bastante o tamanho do arquivo final.
    """
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        paleta = f"{tmp}/paleta.png"
        filtro_paleta = f"fps={fps},scale={largura}:-1:flags=lanczos,palettegen"
        filtro_uso = f"fps={fps},scale={largura}:-1:flags=lanczos[x];[x][1:v]paletteuse"

        subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_path, "-vf", filtro_paleta, paleta],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_path, "-i", paleta,
             "-filter_complex", filtro_uso, gif_path],
            check=True, capture_output=True,
        )


if __name__ == "__main__":
    print(f"Renderizando {TOTAL_FRAMES} quadros ({t_fim:.1f}s a {FPS}fps)...")

    fig_mp4, anim_mp4 = criar_animacao()
    writer_mp4 = animation.FFMpegWriter(fps=FPS, bitrate=2400)
    anim_mp4.save(f"{OUTPUT_BASENAME}.mp4", writer=writer_mp4, dpi=150)
    plt.close(fig_mp4)
    print(f"Animação salva em {OUTPUT_BASENAME}.mp4")

    exportar_gif_via_ffmpeg(f"{OUTPUT_BASENAME}.mp4", f"{OUTPUT_BASENAME}.gif")
    print(f"Animação salva em {OUTPUT_BASENAME}.gif")
