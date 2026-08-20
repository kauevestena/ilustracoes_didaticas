"""

Situação problema: Um cliente os contrata para fazer o levantamento planimétrico de um lote urbano para um processo de retificação de área (disputa de divisas com o vizinho). O lote fica no centro de uma grande metrópole, cercado por arranha-céus de 30 andares. A equipe anterior tentou usar apenas receptores GNSS (GPS RTK), mas o sinal dos satélites “rebatia” nos prédios (efeito multipath) e o equipamento não conseguia solução "fixa", gerando erros de metros na posição.

Solução Proposta: A partir desses marcos, a equipe projeta uma poligonal enquadrada, transportando as coordenadas rua abaixo, através de vértices instalados nas calçadas (usando a Estação Total e prismas), até chegar ao lote do cliente. Os limites da propriedade então são irradiados a partir dos vértices de apoio da poligonal.

Este script gera uma ilustração esquemática (matplotlib, vista em planta) do problema e
da solução descritos acima. Uma poligonal ENQUADRADA parte de um ponto de coordenadas
conhecidas (V1) com orientação azimutal dada por uma visada de RÉ a um segundo ponto
conhecido (V2), avança por vértices de apoio (E1..E5) instalados alternadamente nas
calçadas de um "cânion urbano" (rua ladeada por arranha-céus, onde o GNSS sofre
multipath) e chega a um terceiro ponto conhecido (V3), com checagem angular por uma
visada de VANTE a um quarto ponto conhecido (V4). Os quatro pontos (V1-V4) ficam em
praças de céu aberto, onde o GNSS/RTK funciona normalmente. Os limites do lote do
cliente são então irradiados a partir dos vértices de apoio mais próximos (E3/E4).
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon
from matplotlib.lines import Line2D
import numpy as np

OUTPUT_BASENAME = "poligonal_enquadrada"

# ---------------------------------------------------------------------------
# Paleta e estilo
# ---------------------------------------------------------------------------
COR_PREDIO = "#7C8B9C"
COR_PREDIO_BORDA = "#4A5568"
COR_JANELA = "#D9E4EC"
COR_CEU = "#EAF4FB"
COR_RUA = "#CFCFCF"
COR_CALCADA = "#E8E4DC"
COR_PRACA = "#DCEBD9"
COR_POLIGONAL = "#1F6FEB"
COR_VISADA_ENQUADRE = "#333333"
COR_MARCO = "#B7241F"
COR_IRRADIACAO = "#2E8B57"
COR_LOTE = "#F4C542"
COR_LOTE_BORDA = "#8A6D00"
COR_MULTIPATH = "#C0392B"
COR_DIVISA_VIZINHO = "#555555"

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------------------
# Funções auxiliares de desenho
# ---------------------------------------------------------------------------
def draw_building(ax, x, y, w, h, floors):
    """Desenha um arranha-céu (visto em planta/alçado esquemático) com grade de janelas."""
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=COR_PREDIO, edgecolor=COR_PREDIO_BORDA,
                  linewidth=1.0, zorder=3)
    )
    margin_x = w * 0.15
    margin_y = h * 0.03
    cols = max(2, int(w / 2.6))
    rows = floors
    win_w = (w - 2 * margin_x) / cols * 0.6
    win_h = (h - 2 * margin_y) / rows * 0.55
    gap_x = (w - 2 * margin_x) / cols
    gap_y = (h - 2 * margin_y) / rows
    for r in range(rows):
        for c in range(cols):
            wx = x + margin_x + c * gap_x + (gap_x - win_w) / 2
            wy = y + margin_y + r * gap_y + (gap_y - win_h) / 2
            ax.add_patch(
                Rectangle((wx, wy), win_w, win_h, facecolor=COR_JANELA,
                          edgecolor="none", zorder=4)
            )


def draw_satellite(ax, x, y, scale=1.0):
    """Ícone simplificado de satélite GNSS."""
    s = scale
    ax.add_patch(Rectangle((x - 0.5 * s, y - 0.35 * s), 1.0 * s, 0.7 * s,
                            facecolor="#444444", edgecolor="black",
                            linewidth=0.6, zorder=6))
    for dx in (-1.0 * s, 0.55 * s):
        ax.add_patch(Rectangle((x + dx, y - 0.55 * s), 0.45 * s, 1.1 * s,
                                facecolor="#3B7DD8", edgecolor="black",
                                linewidth=0.5, zorder=6))
    ax.plot([x - 0.55 * s, x - 1.0 * s], [y, y], color="black", lw=0.6, zorder=6)
    ax.plot([x + 0.5 * s, x + 0.55 * s], [y, y], color="black", lw=0.6, zorder=6)


def draw_station(ax, x, y, label, label_side="bottom", color=COR_POLIGONAL):
    """Marca um vertice de apoio da poligonal (estacao total), como triangulo cheio."""
    tri = Polygon(
        [(x, y + 0.9), (x - 0.8, y - 0.7), (x + 0.8, y - 0.7)],
        closed=True, facecolor=color, edgecolor="black", linewidth=0.8, zorder=8,
    )
    ax.add_patch(tri)
    if label_side == "bottom":
        ax.text(x, y - 1.5, label, ha="center", va="top", fontsize=8,
                 fontweight="bold", color=color, zorder=9)
    else:
        ax.text(x, y + 1.6, label, ha="center", va="bottom", fontsize=8,
                 fontweight="bold", color=color, zorder=9)


def draw_known_point(ax, x, y, label, label_side="top"):
    """Marca um ponto/marco de coordenadas conhecidas (E, N), usado para enquadrar a poligonal."""
    ax.add_patch(Circle((x, y), 1.05, facecolor="white", edgecolor=COR_MARCO,
                         linewidth=2.0, zorder=8))
    ax.add_patch(Circle((x, y), 0.32, facecolor=COR_MARCO, edgecolor="none", zorder=9))
    if label_side == "top":
        ax.text(x, y + 2.3, label, ha="center", va="bottom", fontsize=9.5,
                 fontweight="bold", color=COR_MARCO, zorder=9)
        ax.text(x, y - 2.3, "(E, N)", ha="center", va="top", fontsize=6.8,
                 color=COR_MARCO, style="italic", zorder=9)
    else:
        ax.text(x, y - 2.3, label, ha="center", va="top", fontsize=9.5,
                 fontweight="bold", color=COR_MARCO, zorder=9)
        ax.text(x, y + 2.3, "(E, N)", ha="center", va="bottom", fontsize=6.8,
                 color=COR_MARCO, style="italic", zorder=9)


def zigzag_signal(ax, x0, y0, x1, y1, n=3, amp=1.3, color=COR_MULTIPATH, lw=1.3):
    """Linha tracejada em ziguezague simulando reflexao (multipath)."""
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    offs = amp * np.array([0, 1, -1, 0.4])[: len(xs)]
    xs = xs + offs
    ax.plot(xs, ys, linestyle=(0, (2, 2)), color=color, linewidth=lw, zorder=7)


# ---------------------------------------------------------------------------
# Geometria geral (vista em planta): praças (céu aberto) - cânion urbano - praça
# ---------------------------------------------------------------------------
X_MIN, X_MAX = -5, 125
Y_MIN, Y_MAX = -10, 80

WEST_PLAZA = (0, 20)
CANYON = (20, 100)
EAST_PLAZA = (100, 120)

SOUTH_BUILD_TOP = 17          # topo dos predios ao sul (calcada comeca aqui)
SOUTH_SIDEWALK = (17, 20)     # faixa da calcada sul
ROAD = (20, 32)                # faixa da rua (leito carrocavel)
NORTH_SIDEWALK = (32, 35)      # faixa da calcada norte
NORTH_BUILD_BOTTOM = 35        # base dos predios ao norte

Y_SIDEWALK_S = 18.5   # linha onde ficam os vertices da calcada sul
Y_SIDEWALK_N = 33.5   # linha onde ficam os vertices da calcada norte
Y_ROAD_MID = (ROAD[0] + ROAD[1]) / 2

fig, ax = plt.subplots(figsize=(17, 11.5))
ax.set_xlim(X_MIN, X_MAX)
ax.set_ylim(Y_MIN, Y_MAX)
ax.set_aspect("equal")
ax.axis("off")

# Ceu / fundo
ax.add_patch(Rectangle((X_MIN, Y_MIN), X_MAX - X_MIN, Y_MAX - Y_MIN,
                        facecolor=COR_CEU, zorder=0))

# Pracas de ceu aberto (extremos), onde ficam os pontos conhecidos
for px0, px1 in (WEST_PLAZA, EAST_PLAZA):
    ax.add_patch(Rectangle((px0, Y_MIN), px1 - px0, Y_MAX - Y_MIN,
                            facecolor=COR_PRACA, zorder=1))

# Rua e calcadas ao longo de todo o cânion urbano
ax.add_patch(Rectangle((CANYON[0], ROAD[0]), CANYON[1] - CANYON[0], ROAD[1] - ROAD[0],
                        facecolor=COR_RUA, zorder=1))
ax.add_patch(Rectangle((CANYON[0], SOUTH_SIDEWALK[0]), CANYON[1] - CANYON[0],
                        SOUTH_SIDEWALK[1] - SOUTH_SIDEWALK[0], facecolor=COR_CALCADA, zorder=1))
ax.add_patch(Rectangle((CANYON[0], NORTH_SIDEWALK[0]), CANYON[1] - CANYON[0],
                        NORTH_SIDEWALK[1] - NORTH_SIDEWALK[0], facecolor=COR_CALCADA, zorder=1))
ax.plot([CANYON[0], CANYON[1]], [Y_ROAD_MID, Y_ROAD_MID], color="white",
         linestyle=(0, (6, 6)), linewidth=1.2, zorder=2)

# ---------------------------------------------------------------------------
# Arranha-ceus ao longo do cânion, com vao (norte) para o lote do cliente
# ---------------------------------------------------------------------------
buildings_south = [(22, 18, 22), (44, 20, 26), (68, 14, 21), (86, 12, 24)]
for x, w, floors in buildings_south:
    draw_building(ax, x, SOUTH_BUILD_TOP - 25, w, 25, floors)

LOTE_GAP = (44, 82)  # vao na quadra norte onde fica o lote do cliente
buildings_north = [(22, 22, 24), (84, 14, 20)]
for x, w, floors in buildings_north:
    draw_building(ax, x, NORTH_BUILD_BOTTOM, w, 5 + floors * 0.6, floors)

# ---------------------------------------------------------------------------
# Pontos de coordenadas conhecidas que ENQUADRAM a poligonal
#   V1 -> ocupado no inicio, orientado por RE a V2 (azimute conhecido V1-V2)
#   V3 -> ponto de chegada, checado por VANTE a V4 (azimute conhecido V3-V4)
# ---------------------------------------------------------------------------
V1 = (8, 24)
V2 = (16, 41)
V3 = (112, 24)
V4 = (104, 41)

draw_known_point(ax, *V1, "V1", label_side="bottom")
draw_known_point(ax, *V2, "V2", label_side="top")
draw_known_point(ax, *V3, "V3", label_side="bottom")
draw_known_point(ax, *V4, "V4", label_side="top")

# Visadas de enquadramento (RE no inicio, VANTE no fechamento) - azimute conhecido
ax.plot([V1[0], V2[0]], [V1[1], V2[1]], color=COR_VISADA_ENQUADRE, linewidth=1.3,
         linestyle=(0, (5, 3)), zorder=6)
ax.plot([V3[0], V4[0]], [V3[1], V4[1]], color=COR_VISADA_ENQUADRE, linewidth=1.3,
         linestyle=(0, (5, 3)), zorder=6)
ax.text((V1[0] + V2[0]) / 2 - 1.5, (V1[1] + V2[1]) / 2, "RÉ\n(azimute\nconhecido)",
         ha="right", va="center", fontsize=6.8, color=COR_VISADA_ENQUADRE)
ax.text((V3[0] + V4[0]) / 2 + 1.5, (V3[1] + V4[1]) / 2, "VANTE\n(checagem\nangular)",
         ha="left", va="center", fontsize=6.8, color=COR_VISADA_ENQUADRE)

# Satelites GNSS sobre as pracas (onde V1..V4 tem coordenadas obtidas por RTK)
for base in (V1, V2, V3, V4):
    for sx, sy in [(base[0] - 3.2, base[1] + 6.5), (base[0] + 3.2, base[1] + 8.5)]:
        draw_satellite(ax, sx, sy, scale=1.0)
        ax.plot([sx, base[0]], [sy, base[1]], color="#2E8B57", linewidth=0.9,
                 linestyle=(0, (1, 1)), zorder=5)

ax.text(10, 55, "GNSS/RTK com solução fixa\n(praças de céu aberto)",
         ha="center", va="center", fontsize=8, color="#2E8B57")
ax.text(110, 55, "GNSS/RTK com solução fixa\n(praças de céu aberto)",
         ha="center", va="center", fontsize=8, color="#2E8B57")

# ---------------------------------------------------------------------------
# Poligonal enquadrada: vertices de apoio nas calcadas, em ziguezague
# ---------------------------------------------------------------------------
estacoes = [
    ("E1", 32, Y_SIDEWALK_S),
    ("E2", 46, Y_SIDEWALK_N),
    ("E3", 58, Y_SIDEWALK_S),
    ("E4", 70, Y_SIDEWALK_N),
    ("E5", 88, Y_SIDEWALK_S),
]

pontos_poligonal = [V1] + [(x, y) for _, x, y in estacoes] + [V3]
xs_poly = [p[0] for p in pontos_poligonal]
ys_poly = [p[1] for p in pontos_poligonal]
ax.plot(xs_poly, ys_poly, color=COR_POLIGONAL, linewidth=2.2, zorder=7,
         solid_capstyle="round")

for nome, x, y in estacoes:
    side = "top" if y == Y_SIDEWALK_S else "bottom"
    draw_station(ax, x, y, nome, label_side=side)

ax.text(29, Y_ROAD_MID + 3.5,
         "Poligonal enquadrada\n(Estação Total + prismas)\nvértices de apoio sobre as calçadas",
         ha="center", va="center", fontsize=7.8, color=COR_POLIGONAL, fontweight="bold")

# ---------------------------------------------------------------------------
# Lote do cliente (no vao da quadra norte) e irradiacao a partir de E3/E4
# ---------------------------------------------------------------------------
lote_vertices = [(56, 36.5), (67, 37.3), (66, 49.5), (57.5, 50.3)]
lote = Polygon(lote_vertices, closed=True, facecolor=COR_LOTE, alpha=0.6,
                edgecolor=COR_LOTE_BORDA, linewidth=2.0, zorder=5)
ax.add_patch(lote)
cx = sum(v[0] for v in lote_vertices) / 4
cy = sum(v[1] for v in lote_vertices) / 4
ax.text(cx, cy, "Lote do\nCliente", ha="center", va="center", fontsize=8.5,
         fontweight="bold", color="#5C4700", zorder=6)

# divisa em disputa com o vizinho (linha irregular ao lado direito do lote)
divisa = [(67, 37.3), (68.6, 40.5), (66.8, 44.5), (68.2, 49.5), (66, 49.5)]
ax.plot([p[0] for p in divisa], [p[1] for p in divisa], color=COR_DIVISA_VIZINHO,
         linewidth=1.4, linestyle=(0, (5, 2, 1, 2)), zorder=6)
ax.text(70.5, 43.5, "divisa em\ndisputa", ha="left", va="center", fontsize=6.8,
         color=COR_DIVISA_VIZINHO, style="italic")

irrad_origem = {"E3": (58, Y_SIDEWALK_S), "E4": (70, Y_SIDEWALK_N)}
for nome, (ox, oy) in irrad_origem.items():
    for vx, vy in lote_vertices:
        ax.plot([ox, vx], [oy, vy], color=COR_IRRADIACAO, linewidth=0.9,
                 linestyle=(0, (4, 3)), zorder=4, alpha=0.85)

ax.text(61.5, 52.6, "Irradiação dos limites\ndo lote a partir de E3/E4",
         ha="center", va="bottom", fontsize=7.8, color=COR_IRRADIACAO, fontweight="bold")

# ---------------------------------------------------------------------------
# Efeito multipath junto ao lote (ilustra o problema original)
# ---------------------------------------------------------------------------
sat_mp = (63, 68)
draw_satellite(ax, *sat_mp, scale=1.2)
bounce = (84, 45)  # ponto de reflexao na face do predio a leste do lote
zigzag_signal(ax, sat_mp[0], sat_mp[1] - 1.0, bounce[0], bounce[1], n=3, amp=1.5)
ax.plot([bounce[0]], [bounce[1]], marker="x", color=COR_MULTIPATH, markersize=9,
         markeredgewidth=2.2, zorder=7)
ax.plot([bounce[0], 63], [bounce[1], 34.3], color=COR_MULTIPATH, linewidth=1.3,
         linestyle=(0, (2, 2)), zorder=7)
ax.text(63, 69.6, "Multipath: sinal reflete nos prédios\nGNSS sem solução fixa junto ao lote",
         ha="center", va="bottom", fontsize=7.8, color=COR_MULTIPATH, fontweight="bold")

# ---------------------------------------------------------------------------
# Titulo
# ---------------------------------------------------------------------------
ax.text(60, 78.5, "Poligonal Enquadrada em Ambiente Urbano",
         ha="center", va="top", fontsize=18, fontweight="bold", color="#1A1A1A")
ax.text(60, 75.4,
         "Poligonal enquadrada entre dois pares de pontos conhecidos (V1-V2 e V3-V4), "
         "apoiada nas calçadas, com limites do lote obtidos por irradiação",
         ha="center", va="top", fontsize=9.8, color="#333333", style="italic")

# ---------------------------------------------------------------------------
# Legenda
# ---------------------------------------------------------------------------
legend_elements = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
           markeredgecolor=COR_MARCO, markeredgewidth=2, markersize=10,
           label="Ponto de coordenadas conhecidas (E, N) — enquadra a poligonal"),
    Line2D([0], [0], marker="^", color="none", markerfacecolor=COR_POLIGONAL,
           markeredgecolor="black", markersize=10,
           label="Vértice de apoio da poligonal (estação total)"),
    Line2D([0], [0], color=COR_POLIGONAL, linewidth=2.2,
           label="Poligonal enquadrada (visadas Estação Total + prisma)"),
    Line2D([0], [0], color=COR_VISADA_ENQUADRE, linewidth=1.3, linestyle=(0, (5, 3)),
           label="Visada de Ré / Vante (azimute conhecido, enquadramento)"),
    Line2D([0], [0], color=COR_IRRADIACAO, linewidth=1.4, linestyle=(0, (4, 3)),
           label="Irradiação dos limites do lote"),
    Rectangle((0, 0), 1, 1, facecolor=COR_LOTE, alpha=0.6, edgecolor=COR_LOTE_BORDA,
              label="Lote do cliente"),
    Rectangle((0, 0), 1, 1, facecolor=COR_PREDIO, edgecolor=COR_PREDIO_BORDA,
              label="Edificações (arranha-céus ~30 andares)"),
    Line2D([0], [0], color=COR_MULTIPATH, linewidth=1.3, linestyle=(0, (2, 2)),
           label="Sinal GNSS com multipath (sem solução fixa)"),
]
ax.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.5, -0.07),
          ncol=2, fontsize=8.6, frameon=True, framealpha=0.95, borderpad=1.0)

fig.tight_layout()

if __name__ == "__main__":
    fig.savefig(f"{OUTPUT_BASENAME}.png", dpi=220, bbox_inches="tight")
    fig.savefig(f"{OUTPUT_BASENAME}.svg", bbox_inches="tight")
    print(f"Ilustração salva em {OUTPUT_BASENAME}.png e {OUTPUT_BASENAME}.svg")
