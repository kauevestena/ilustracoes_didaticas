"""
Animação didática: 4 coordenadas conhecidas (E, N), uma em cada quadrante de um sistema
cartesiano ortogonal, a partir das quais se deriva, passo a passo, distâncias entre pontos,
ângulos internos do polígono formado, azimutes dos alinhamentos e a área do polígono
(fórmula de Gauss / shoelace).

Sequência da animação:
  1) Sistema cartesiano com os 4 quadrantes identificados;
  2) As 4 coordenadas surgem uma a uma (P1..P4), uma em cada quadrante;
  3) Pausa (duração ajustável em PAUSA_SEGUNDOS) antes de iniciar as deduções;
  4) Etapa 1 — distâncias entre os pontos (consecutivos, fechando o polígono);
  5) Etapa 2 — ângulos internos do polígono;
  6) Etapa 3 — azimutes de cada alinhamento (a partir do Norte, sentido horário);
  7) Etapa 4 — área do polígono formado pelos 4 pontos.

Requer o binário `ffmpeg` no PATH: é usado tanto para exportar o .mp4 quanto para gerar
o .gif (por conversão com paleta otimizada a partir do .mp4 já renderizado).
"""

import math

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Polygon as MplPolygon, Rectangle

OUTPUT_BASENAME = "coordenadas_quadrantes"

# ---------------------------------------------------------------------------
# Parâmetros globais de tempo (ajuste livremente para sintonizar o ritmo)
# ---------------------------------------------------------------------------
FPS = 20                    # quadros por segundo do vídeo/gif final
PAUSA_SEGUNDOS = 3.0        # <<< AJUSTE AQUI: pausa entre a exibição das 4 coordenadas
                             #     e o início da dedução das grandezas derivadas
DUR_INTRO = 1.5              # plano cartesiano vazio, só com os quadrantes
DUR_ENTRE_PONTOS = 1.3       # intervalo entre o surgimento de cada ponto
DUR_ENTRE_ETAPAS = 0.4       # pequena pausa de transição entre etapas
DUR_ENTRE_ELEMENTOS = 1.4    # intervalo entre a revelação de cada distância/ângulo/azimute
DUR_PREENCHIMENTO_AREA = 1.2 # tempo até a área ficar totalmente revelada
DUR_FINAL = 4.0              # tempo de exibição do resumo final, com tudo na tela

# ---------------------------------------------------------------------------
# Dados: 4 coordenadas conhecidas, uma em cada quadrante (convenção topográfica E, N)
# ---------------------------------------------------------------------------
PONTOS = [
    ("P1", 8.0, 6.0),    # Quadrante I  (NE)
    ("P2", -5.0, 7.0),   # Quadrante II (NO)
    ("P3", -6.0, -4.0),  # Quadrante III (SO)
    ("P4", 7.0, -5.0),   # Quadrante IV (SE)
]
NOMES = [p[0] for p in PONTOS]
COORDS = [(p[1], p[2]) for p in PONTOS]
N_PONTOS = len(PONTOS)

COR_PONTOS = ["#1F6FEB", "#2E8B57", "#C0392B", "#8A2BE2"]
COR_DIST = "#1A1A1A"
COR_ANG = "#B7241F"
COR_AZ = "#0B7285"
COR_AREA = "#F4C542"
COR_AREA_BORDA = "#8A6D00"

LIM = 12.5

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------------------
# Geometria: distâncias, azimutes, ângulos internos e área (fórmula de Gauss)
# ---------------------------------------------------------------------------
def distancia(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def azimute(a, b):
    """Azimute (graus) do alinhamento a->b, medido a partir do Norte, sentido horário."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    ang = math.degrees(math.atan2(dy, dx))
    return (90 - ang) % 360


def angulo_interno(anterior, v, proximo):
    """Ângulo interno (graus) do polígono no vértice v, assumindo vértices em sentido anti-horário."""
    ang_ant = math.degrees(math.atan2(anterior[1] - v[1], anterior[0] - v[0])) % 360
    ang_prox = math.degrees(math.atan2(proximo[1] - v[1], proximo[0] - v[0])) % 360
    theta1, theta2 = ang_prox, ang_ant
    if theta2 <= theta1:
        theta2 += 360
    return theta1, theta2, theta2 - theta1


def area_poligono(pts):
    """Área pela fórmula de Gauss (shoelace)."""
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


# ---------------------------------------------------------------------------
# Escala de tempo da animação (calculada a partir dos parâmetros acima)
# ---------------------------------------------------------------------------
t_intro_fim = DUR_INTRO

t_pontos = [t_intro_fim + i * DUR_ENTRE_PONTOS for i in range(N_PONTOS)]
t_pontos_fim = t_pontos[-1] + DUR_ENTRE_PONTOS

t_pausa_ini = t_pontos_fim
t_pausa_fim = t_pausa_ini + PAUSA_SEGUNDOS

t_dist_ini = t_pausa_fim + DUR_ENTRE_ETAPAS
t_dist = [t_dist_ini + i * DUR_ENTRE_ELEMENTOS for i in range(N_PONTOS)]
t_dist_fim = t_dist[-1] + DUR_ENTRE_ELEMENTOS

t_ang_ini = t_dist_fim + DUR_ENTRE_ETAPAS
t_ang = [t_ang_ini + i * DUR_ENTRE_ELEMENTOS for i in range(N_PONTOS)]
t_ang_fim = t_ang[-1] + DUR_ENTRE_ELEMENTOS

t_az_ini = t_ang_fim + DUR_ENTRE_ETAPAS
t_az = [t_az_ini + i * DUR_ENTRE_ELEMENTOS for i in range(N_PONTOS)]
t_az_fim = t_az[-1] + DUR_ENTRE_ELEMENTOS

t_area_ini = t_az_fim + DUR_ENTRE_ETAPAS
t_area_fim = t_area_ini + DUR_PREENCHIMENTO_AREA

t_fim = t_area_fim + DUR_FINAL
TOTAL_FRAMES = int(math.ceil(t_fim * FPS))


# ---------------------------------------------------------------------------
# Funções de desenho
# ---------------------------------------------------------------------------
def configurar_eixos(ax):
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM - 0.5, LIM + 3.0)
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    ax.add_patch(Rectangle((0, 0), LIM, LIM, facecolor="#EAF4FB", alpha=0.6, zorder=0))
    ax.add_patch(Rectangle((-LIM, 0), LIM, LIM, facecolor="#EAF9EF", alpha=0.6, zorder=0))
    ax.add_patch(Rectangle((-LIM, -LIM), LIM, LIM, facecolor="#FDEDE9", alpha=0.6, zorder=0))
    ax.add_patch(Rectangle((0, -LIM), LIM, LIM, facecolor="#F5EEFB", alpha=0.6, zorder=0))

    ax.set_xticks(range(-12, 13, 2))
    ax.set_yticks(range(-12, 13, 2))
    ax.tick_params(labelsize=7)
    ax.grid(True, linewidth=0.4, color="#CCCCCC", zorder=1)

    ax.axhline(0, color="black", linewidth=1.4, zorder=2)
    ax.axvline(0, color="black", linewidth=1.4, zorder=2)
    ax.annotate("", xy=(LIM, 0), xytext=(LIM - 0.6, 0),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.4), zorder=2)
    ax.annotate("", xy=(0, LIM), xytext=(0, LIM - 0.6),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.4), zorder=2)
    ax.text(LIM + 0.3, -0.7, "E (m)", fontsize=11, fontweight="bold", zorder=2)
    ax.text(0.3, LIM + 0.2, "N (m)", fontsize=11, fontweight="bold", zorder=2)

    ax.text(LIM * 0.85, LIM * 0.92, "Quadrante I\n(NE)", ha="center", fontsize=9,
            color="#31708f", style="italic", zorder=2)
    ax.text(-LIM * 0.85, LIM * 0.92, "Quadrante II\n(NO)", ha="center", fontsize=9,
            color="#3c763d", style="italic", zorder=2)
    ax.text(-LIM * 0.85, -LIM * 0.92, "Quadrante III\n(SO)", ha="center", fontsize=9,
            color="#a94442", style="italic", zorder=2)
    ax.text(LIM * 0.85, -LIM * 0.92, "Quadrante IV\n(SE)", ha="center", fontsize=9,
            color="#6f4a8e", style="italic", zorder=2)

    ax.set_xlabel("")
    ax.set_ylabel("")


def desenhar_ponto(ax, nome, x, y, cor):
    ax.plot(x, y, marker="o", markersize=9, color=cor, markeredgecolor="black",
             markeredgewidth=1.0, zorder=6)
    va = "bottom" if y >= 0 else "top"
    dy = 0.9 if y >= 0 else -1.3
    ax.text(x, y + dy, f"{nome} (E={x:.0f}; N={y:.0f})", ha="center", va=va,
             fontsize=9, fontweight="bold", color=cor, zorder=7,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=cor,
                        linewidth=0.8, alpha=0.92))


def desenhar_distancia(ax, a, b, nome_a, nome_b, cor=COR_DIST):
    d = distancia(a, b)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=cor, linewidth=1.8, zorder=4)
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    ax.text(mx, my, f"{nome_a}-{nome_b}\n{d:.2f} m", ha="center", va="center", fontsize=8,
             color=cor, fontweight="bold", zorder=8,
             bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=cor,
                        linewidth=0.6, alpha=0.92))


def desenhar_angulo(ax, anterior, v, proximo, cor=COR_ANG, raio=1.6):
    theta1, theta2, valor = angulo_interno(anterior, v, proximo)
    arco = Arc(v, 2 * raio, 2 * raio, angle=0, theta1=theta1, theta2=theta2,
               color=cor, linewidth=1.6, zorder=5)
    ax.add_patch(arco)
    meio = math.radians((theta1 + theta2) / 2)
    lx, ly = v[0] + (raio + 0.55) * math.cos(meio), v[1] + (raio + 0.55) * math.sin(meio)
    ax.text(lx, ly, f"{valor:.1f}°", ha="center", va="center", fontsize=8, color=cor,
             fontweight="bold", zorder=8,
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=cor,
                        linewidth=0.5, alpha=0.92))


def desenhar_azimute(ax, a, b, cor=COR_AZ, raio=2.4, comp_norte=2.8):
    dx, dy = b[0] - a[0], b[1] - a[1]
    ang_linha = math.degrees(math.atan2(dy, dx)) % 360
    az = (90 - ang_linha) % 360

    ax.plot([a[0], a[0]], [a[1], a[1] + comp_norte], color=cor, linewidth=1.1,
             linestyle=(0, (4, 2)), zorder=4)
    ax.annotate("", xy=(a[0], a[1] + comp_norte), xytext=(a[0], a[1] + comp_norte - 0.5),
                arrowprops=dict(arrowstyle="->", color=cor, lw=1.1), zorder=4)
    ax.text(a[0] + 0.15, a[1] + comp_norte, "N", color=cor, fontsize=8, fontweight="bold", zorder=4)

    theta1, theta2 = ang_linha, 90.0
    if theta2 < theta1:
        theta2 += 360
    arco = Arc(a, 2 * raio, 2 * raio, angle=0, theta1=theta1, theta2=theta2, color=cor,
               linewidth=1.3, linestyle=(0, (3, 2)), zorder=4)
    ax.add_patch(arco)
    meio = math.radians((theta1 + theta2) / 2)
    lx, ly = a[0] + (raio + 0.5) * math.cos(meio), a[1] + (raio + 0.5) * math.sin(meio)
    ax.text(lx, ly, f"Az={az:.1f}°", ha="center", va="center", fontsize=8, color=cor,
             fontweight="bold", zorder=8,
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=cor,
                        linewidth=0.5, alpha=0.92))


def desenhar_area(ax, coords, cor=COR_AREA, borda=COR_AREA_BORDA):
    area = area_poligono(coords)
    poligono = MplPolygon(coords, closed=True, facecolor=cor, edgecolor=borda,
                           linewidth=2.0, alpha=0.45, zorder=3)
    ax.add_patch(poligono)
    cx = sum(p[0] for p in coords) / len(coords)
    cy = sum(p[1] for p in coords) / len(coords)
    ax.text(cx, cy, f"Área =\n{area:.2f} m²", ha="center", va="center", fontsize=10.5,
             fontweight="bold", color="#5C4700", zorder=8,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=borda,
                        linewidth=1.0, alpha=0.94))


def desenhar_pausa(ax, t):
    restante = max(0.0, t_pausa_fim - t)
    ax.text(0, 0, f"Coordenadas lançadas.\nVamos derivar grandezas a partir delas...\n"
                    f"pausa: {restante:0.1f}s",
             ha="center", va="center", fontsize=12, fontweight="bold", color="#333333",
             zorder=9,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#333333",
                        linewidth=1.2, alpha=0.94))


def etapa_titulo(t):
    if t < t_intro_fim:
        return "Sistema cartesiano ortogonal — 4 quadrantes"
    if t < t_pontos_fim:
        return "Lançamento das coordenadas conhecidas (E, N)"
    if t < t_pausa_fim:
        return "Coordenadas lançadas — preparando a dedução das grandezas"
    if t < t_dist_fim:
        return "Etapa 1 de 4 — Distâncias entre os pontos"
    if t < t_ang_fim:
        return "Etapa 2 de 4 — Ângulos internos do polígono"
    if t < t_az_fim:
        return "Etapa 3 de 4 — Azimutes dos alinhamentos (a partir do Norte)"
    if t < t_area_fim:
        return "Etapa 4 de 4 — Área do polígono (fórmula de Gauss)"
    return "Resumo: distâncias, ângulos, azimutes e área — tudo derivado das coordenadas"


def desenhar_frame(ax, t):
    ax.clear()
    configurar_eixos(ax)

    ax.text(0, LIM + 1.9, etapa_titulo(t), ha="center", va="top", fontsize=12.5,
             fontweight="bold", color="#1A1A1A", zorder=10)

    if t >= t_pausa_fim:
        if t >= t_area_ini:
            desenhar_area(ax, COORDS)

        for i in range(N_PONTOS):
            if t >= t_dist[i]:
                a, b = COORDS[i], COORDS[(i + 1) % N_PONTOS]
                desenhar_distancia(ax, a, b, NOMES[i], NOMES[(i + 1) % N_PONTOS])

        for i in range(N_PONTOS):
            if t >= t_ang[i]:
                anterior = COORDS[i - 1]
                v = COORDS[i]
                proximo = COORDS[(i + 1) % N_PONTOS]
                desenhar_angulo(ax, anterior, v, proximo)

        for i in range(N_PONTOS):
            if t >= t_az[i]:
                a, b = COORDS[i], COORDS[(i + 1) % N_PONTOS]
                desenhar_azimute(ax, a, b)

    for i, (nome, x, y) in enumerate(PONTOS):
        if t >= t_pontos[i]:
            desenhar_ponto(ax, nome, x, y, COR_PONTOS[i])

    if t_pausa_ini <= t < t_pausa_fim:
        desenhar_pausa(ax, t)


# ---------------------------------------------------------------------------
# Montagem da animação
# ---------------------------------------------------------------------------
def criar_animacao():
    """Cria uma figura/animação novas. Evita reaproveitar a mesma figura entre
    exportações com dpi diferentes (o buffer RGBA do canvas do PillowWriter fica
    com stride incorreto se a figura já tiver sido usada por outro writer/dpi,
    produzindo um GIF com um efeito de cisalhamento/distorção diagonal)."""
    fig, ax = plt.subplots(figsize=(9.2, 10.2))
    fig.suptitle("Coordenadas, Distâncias, Ângulos, Azimutes e Área",
                 fontsize=15, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.965))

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
