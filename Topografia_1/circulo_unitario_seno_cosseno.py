"""
Animação didática: de onde vêm o seno e o cosseno — o círculo trigonométrico (unitário),
a ponte para a convenção topográfica de azimute, e a demonstração de que, quando o círculo
cresce (formando triângulos retângulos maiores — a entidade básica em Topografia), as
razões seno e cosseno permanecem exatamente as mesmas.

Sequência da animação:
  1) Círculo unitário estático, eixos x/y "de matemática";
  2) Um vetor-raio varre de 0° até o ângulo θ escolhido;
  3) Ao chegar em θ, revelam-se as projeções (catetos) e o ponto P = (cos θ, sin θ);
  4) Painel mostrando seno e cosseno como RAZÕES (cateto/hipotenusa), não como tamanhos fixos;
  5) Pausa + ponte para a Topografia: o ângulo passa a ser medido a partir do Norte (eixo N),
     sentido horário — o azimute α = 90° − θ — e os eixos são relabelados E/N;
  6) O círculo (e o triângulo) cresce: R vai de 1 até R_MAX, com α fixo. Um painel ao vivo
     mostra E, N e R crescendo, enquanto sin α = E/R e cos α = N/R permanecem constantes;
  7) Congelamento em um leque de triângulos semelhantes (R = 1, 2, 3, R_MAX), todos com o
     mesmo ângulo α, provando numericamente que a razão não muda com o tamanho;
  8) Resumo final, ligando ΔE = D·sin α e ΔN = D·cos α ao cálculo de coordenadas usado em
     poligonais (a mesma relação usada em azimute() no script coordenadas_quadrantes.py).

Requer o binário `ffmpeg` no PATH: usado tanto para exportar o .mp4 quanto para gerar o
.gif (por conversão com paleta otimizada a partir do .mp4 já renderizado).
"""

import math

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Polygon as MplPolygon

OUTPUT_BASENAME = "circulo_unitario_seno_cosseno"

# ---------------------------------------------------------------------------
# Parâmetros globais de tempo (ajuste livremente para sintonizar o ritmo)
# ---------------------------------------------------------------------------
FPS = 20                        # quadros por segundo do vídeo/gif final
DUR_INTRO = 1.5                  # círculo unitário estático, eixos x/y
DUR_SWEEP = 1.8                  # vetor-raio varrendo de 0° até θ
DUR_HOLD_TRIANGLE = 2.0          # triângulo + coordenadas do ponto em exibição
DUR_ENTRE_ETAPAS = 0.4           # pequena pausa de transição entre etapas
DUR_HOLD_RATIO = 3.0             # painel "seno/cosseno como razão" (convenção matemática)
PAUSA_BRIDGE_SEGUNDOS = 3.0      # <<< AJUSTE AQUI: pausa antes da ponte para a Topografia
DUR_BRIDGE_TRANSICAO = 1.6       # crossfade dos rótulos/arcos para a convenção topográfica
DUR_GROW = 3.5                   # crescimento do círculo/triângulo: R de 1 até R_MAX
DUR_NESTED_HOLD = 3.5            # leque de triângulos semelhantes em exibição
DUR_FINAL = 4.5                  # resumo final, com tudo na tela

# ---------------------------------------------------------------------------
# Dados: ângulo escolhido e raio máximo do crescimento
# ---------------------------------------------------------------------------
THETA_DEG = 55.0                 # ângulo matemático (a partir de +x, anti-horário)
ALPHA_DEG = 90.0 - THETA_DEG     # azimute topográfico correspondente (a partir do Norte)
R_MAX = 4.0
NESTED_RS = [1.0, 2.0, 3.0, R_MAX]

COR_CIRCULO = "#9AA5B1"
COR_VETOR = "#1F6FEB"
COR_CATETO_E = "#C0392B"         # cateto horizontal: cos θ / E
COR_CATETO_N = "#2E8B57"         # cateto vertical: sin θ / N
COR_ARCO_THETA = "#8A2BE2"
COR_ARCO_ALPHA = "#0B7285"
COR_TEXTO = "#1A1A1A"
COR_PAINEL_BORDA = "#333333"
CORES_LEQUE = ["#CFE0F5", "#9CC3EA", "#5B9BD9"]  # para NESTED_RS[:-1] (o maior é o vetor atual)
COR_LABEL_LEQUE = "#1C3D5A"

LIM = R_MAX + 1.3
X_MIN, X_MAX = -0.9, LIM
Y_MIN, Y_MAX = -0.9, LIM + 0.5

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------------------
# Geometria
# ---------------------------------------------------------------------------
def ponto_no_circulo(ang_deg, raio=1.0):
    ang = math.radians(ang_deg)
    return raio * math.cos(ang), raio * math.sin(ang)


# ---------------------------------------------------------------------------
# Escala de tempo da animação (calculada a partir dos parâmetros acima)
# ---------------------------------------------------------------------------
t_intro_fim = DUR_INTRO

t_sweep_ini = t_intro_fim
t_sweep_fim = t_sweep_ini + DUR_SWEEP

t_triangle_ini = t_sweep_fim
t_triangle_fim = t_triangle_ini + DUR_HOLD_TRIANGLE

t_ratio_ini = t_triangle_fim + DUR_ENTRE_ETAPAS
t_ratio_fim = t_ratio_ini + DUR_HOLD_RATIO

t_pausa_ini = t_ratio_fim
t_pausa_fim = t_pausa_ini + PAUSA_BRIDGE_SEGUNDOS

t_bridge_ini = t_pausa_fim
t_bridge_fim = t_bridge_ini + DUR_BRIDGE_TRANSICAO

t_grow_ini = t_bridge_fim + DUR_ENTRE_ETAPAS
t_grow_fim = t_grow_ini + DUR_GROW

t_nested_ini = t_grow_fim + DUR_ENTRE_ETAPAS
t_nested_fim = t_nested_ini + DUR_NESTED_HOLD

t_final_ini = t_nested_fim
t_fim = t_final_ini + DUR_FINAL
TOTAL_FRAMES = int(math.ceil(t_fim * FPS))


def _clamp01(v):
    return max(0.0, min(1.0, v))


def angulo_atual(t):
    if t < t_sweep_ini:
        return 0.0
    if t >= t_sweep_fim:
        return THETA_DEG
    return _clamp01((t - t_sweep_ini) / DUR_SWEEP) * THETA_DEG


def raio_atual(t):
    if t < t_grow_ini:
        return 1.0
    if t >= t_grow_fim:
        return R_MAX
    frac = _clamp01((t - t_grow_ini) / DUR_GROW)
    return 1.0 + frac * (R_MAX - 1.0)


def frac_bridge(t):
    if t <= t_bridge_ini:
        return 0.0
    if t >= t_bridge_fim:
        return 1.0
    return _clamp01((t - t_bridge_ini) / DUR_BRIDGE_TRANSICAO)


def etapa_titulo(t):
    if t < t_intro_fim:
        return "O círculo trigonométrico (unitário)"
    if t < t_sweep_fim:
        return "Um vetor-raio varre o ângulo θ, a partir do eixo x"
    if t < t_ratio_fim:
        return "O ponto P = (cos θ, sin θ) e o triângulo retângulo formado"
    if t < t_pausa_fim:
        return "Pausa — preparando a ponte para a convenção da Topografia"
    if t < t_grow_fim:
        return "Ponte para a Topografia: ângulo medido a partir do Norte (azimute α)"
    if t < t_nested_fim:
        return "O círculo cresce: mesmo ângulo, mesma razão seno/cosseno"
    return "Resumo: de sin α e cos α às coordenadas (ΔE, ΔN) de uma poligonal"


# ---------------------------------------------------------------------------
# Funções de desenho
# ---------------------------------------------------------------------------
def texto_crossfade(ax, x, y, texto_a, texto_b, frac, **kwargs):
    """Desenha dois textos na mesma posição, com opacidade cruzada conforme frac (0->1)."""
    if frac < 0.98 and texto_a:
        ax.text(x, y, texto_a, alpha=1.0 - frac, **kwargs)
    if frac > 0.02 and texto_b:
        ax.text(x, y, texto_b, alpha=frac, **kwargs)


def desenhar_painel(ax, texto, x=None, y=None, fontsize=9.3, ha="right", va="top"):
    if x is None:
        x = X_MAX - 0.1
    if y is None:
        y = Y_MAX - 0.75
    ax.text(x, y, texto, ha=ha, va=va, fontsize=fontsize, color=COR_TEXTO,
             family="monospace", zorder=9,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                        edgecolor=COR_PAINEL_BORDA, linewidth=1.0, alpha=0.94))


def desenhar_arco_referencia(ax, raio, cor, alpha=1.0, linewidth=1.4):
    """Arco no 1º quadrante (com pequena folga além dos eixos) representando o círculo
    de raio dado — evita desenhar o círculo completo, que exigiria espaço negativo extra
    e seria cortado pelos limites do quadro para R grande."""
    arco = Arc((0, 0), 2 * raio, 2 * raio, angle=0, theta1=-8, theta2=98, color=cor,
               linewidth=linewidth, linestyle=(0, (5, 3)), alpha=alpha, zorder=1)
    ax.add_patch(arco)


def configurar_eixos(ax, t):
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.axhline(0, color="black", linewidth=1.3, zorder=2)
    ax.axvline(0, color="black", linewidth=1.3, zorder=2)
    ax.annotate("", xy=(X_MAX, 0), xytext=(X_MAX - 0.5, 0),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.3), zorder=2)
    ax.annotate("", xy=(0, Y_MAX - 0.6), xytext=(0, Y_MAX - 1.1),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.3), zorder=2)

    fb = frac_bridge(t)
    texto_crossfade(ax, X_MAX - 0.08, -0.4, "x", "E (Leste)", fb,
                      ha="right", va="top", fontsize=11, fontweight="bold",
                      color=COR_TEXTO, zorder=2)
    texto_crossfade(ax, 0.15, Y_MAX - 0.65, "y", "N (Norte)", fb,
                      ha="left", va="top", fontsize=11, fontweight="bold",
                      color=COR_TEXTO, zorder=2)

    desenhar_arco_referencia(ax, 1.0, COR_CIRCULO)
    if t < t_nested_ini:
        ax.text(0.72, 0.78, "R = 1", fontsize=7.5, color=COR_CIRCULO, style="italic", zorder=1)

    R_vec = raio_atual(t)
    if R_vec > 1.02:
        desenhar_arco_referencia(ax, R_vec, COR_VETOR, alpha=0.35, linewidth=1.1)

    ax.text((X_MIN + X_MAX) / 2, Y_MAX - 0.15, etapa_titulo(t), ha="center", va="top",
             fontsize=12.0, fontweight="bold", color=COR_TEXTO, zorder=10)


def desenhar_vetor(ax, x, y, cor=COR_VETOR):
    ax.annotate("", xy=(x, y), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=cor, lw=2.4), zorder=6)
    ax.plot(x, y, marker="o", markersize=7, color=cor, markeredgecolor="black",
             markeredgewidth=0.8, zorder=7)


def desenhar_arco_angulo(ax, t):
    ang = angulo_atual(t)
    raio_arco = 0.62
    if t < t_triangle_ini:
        if ang > 0.5:
            arco = Arc((0, 0), 2 * raio_arco, 2 * raio_arco, angle=0, theta1=0, theta2=ang,
                       color=COR_ARCO_THETA, linewidth=1.6, alpha=0.7, zorder=5)
            ax.add_patch(arco)
        return

    fb = frac_bridge(t)
    if fb < 0.98:
        arco_theta = Arc((0, 0), 2 * raio_arco, 2 * raio_arco, angle=0, theta1=0, theta2=THETA_DEG,
                          color=COR_ARCO_THETA, linewidth=1.8, alpha=1.0 - fb, zorder=5)
        ax.add_patch(arco_theta)
        meio = math.radians(THETA_DEG / 2)
        lx, ly = (raio_arco + 0.3) * math.cos(meio), (raio_arco + 0.3) * math.sin(meio)
        ax.text(lx, ly, f"θ = {THETA_DEG:.0f}°", ha="center", va="center", fontsize=8.5,
                 color=COR_ARCO_THETA, fontweight="bold", alpha=1.0 - fb, zorder=8)
    if fb > 0.02:
        arco_alpha = Arc((0, 0), 2 * raio_arco, 2 * raio_arco, angle=0, theta1=THETA_DEG, theta2=90,
                          color=COR_ARCO_ALPHA, linewidth=1.8, alpha=fb, zorder=5)
        ax.add_patch(arco_alpha)
        meio = math.radians((THETA_DEG + 90) / 2)
        lx, ly = (raio_arco + 0.3) * math.cos(meio), (raio_arco + 0.3) * math.sin(meio)
        ax.text(lx, ly, f"α = {ALPHA_DEG:.0f}°", ha="center", va="center", fontsize=8.5,
                 color=COR_ARCO_ALPHA, fontweight="bold", alpha=fb, zorder=8)
    if 0.08 < fb < 0.96:
        ax.text(X_MIN + 0.15, Y_MAX - 0.85, "θ + α = 90°  (ângulos complementares)",
                 ha="left", va="top", fontsize=9, color=COR_TEXTO, style="italic",
                 alpha=min(1.0, 4 * fb * (1 - fb) * 1.6), zorder=8)


def desenhar_triangulo(ax, x, y, R_vec, t):
    fb = frac_bridge(t)
    ax.plot([0, x], [0, 0], color=COR_CATETO_E, linewidth=2.0, zorder=4)
    ax.plot([x, x], [0, y], color=COR_CATETO_N, linewidth=2.0, zorder=4)
    ax.plot([0, x], [y, y], color=COR_CATETO_N, linewidth=0.8, linestyle=(0, (3, 2)),
             alpha=0.6, zorder=3)

    mx_e, my_e = x / 2, -0.28
    texto_crossfade(ax, mx_e, my_e, f"cos θ = {x:.3f}", f"E = sin α = {x:.3f}", fb,
                      ha="center", va="top", fontsize=8.3, color=COR_CATETO_E,
                      fontweight="bold", zorder=8,
                      bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                                 edgecolor=COR_CATETO_E, linewidth=0.6, alpha=0.9))

    mx_n, my_n = x + 0.18, y / 2
    texto_crossfade(ax, mx_n, my_n, f"sin θ = {y:.3f}", f"N = cos α = {y:.3f}", fb,
                      ha="left", va="center", fontsize=8.3, color=COR_CATETO_N,
                      fontweight="bold", zorder=8,
                      bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                                 edgecolor=COR_CATETO_N, linewidth=0.6, alpha=0.9))

    lx, ly = x / 2 - 0.35, y / 2 + 0.35
    texto_crossfade(ax, lx, ly, f"R = {R_vec:.2f} (hipotenusa)", f"D = R = {R_vec:.2f} (distância)", fb,
                      ha="center", va="center", fontsize=8.0, color=COR_VETOR, fontweight="bold",
                      rotation=math.degrees(math.atan2(y, x)) if x else 90, zorder=8)

    dy_label = 0.35 if y >= 0 else -0.6
    texto_crossfade(ax, x, y + dy_label,
                      f"P = (cos θ, sin θ) = ({x / R_vec:.3f}, {y / R_vec:.3f})" if R_vec else "",
                      f"(E, N) = (sin α, cos α)·R = ({x:.2f}, {y:.2f})", fb,
                      ha="center", va="bottom", fontsize=8.6, color=COR_TEXTO, fontweight="bold",
                      zorder=8,
                      bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                 edgecolor=COR_VETOR, linewidth=0.7, alpha=0.92))


def desenhar_pausa_bridge(ax, t):
    restante = max(0.0, t_pausa_fim - t)
    desenhar_painel(
        ax,
        "Seno e cosseno já apareceram como razões entre catetos e hipotenusa.\n"
        "Na Topografia, o ângulo (azimute) é medido a partir do Norte,\n"
        "no sentido horário — não a partir do eixo x, sentido anti-horário.\n\n"
        f"pausa: {restante:0.1f}s",
        x=(X_MIN + X_MAX) / 2, y=(Y_MIN + Y_MAX) / 2, ha="center", va="center", fontsize=10.0,
    )


def desenhar_leque(ax, t, mostrar_tabela=True):
    for raio_step, cor in zip(NESTED_RS[:-1], CORES_LEQUE):
        xs, ys = ponto_no_circulo(THETA_DEG, raio_step)
        poligono = MplPolygon([(0, 0), (xs, 0), (xs, ys)], closed=True, facecolor=cor,
                                edgecolor=cor, linewidth=1.3, alpha=0.55, zorder=2)
        ax.add_patch(poligono)
        ax.text(xs + 0.08, ys / 2, f"R={raio_step:.0f}", fontsize=7.6, color=COR_LABEL_LEQUE,
                 fontweight="bold", zorder=3)

    if not mostrar_tabela:
        return

    linhas = ["Mesmo ângulo α, triângulos semelhantes:\n"]
    for raio_step in NESTED_RS:
        xs, ys = ponto_no_circulo(THETA_DEG, raio_step)
        linhas.append(
            f"R={raio_step:.0f}:  E={xs:5.2f}  N={ys:5.2f}   "
            f"sinα=E/R={xs / raio_step:.3f}   cosα=N/R={ys / raio_step:.3f}"
        )
    linhas.append("\nA razão (seno, cosseno) não muda com o tamanho do triângulo.")
    desenhar_painel(ax, "\n".join(linhas), fontsize=8.6)


def desenhar_readout_crescimento(ax, R_vec, x, y):
    texto = (
        f"R (distância) = {R_vec:.2f}\n"
        f"E = R·sin α = {x:.2f}\n"
        f"N = R·cos α = {y:.2f}\n\n"
        f"sin α = E/R = {x / R_vec:.3f}  (constante)\n"
        f"cos α = N/R = {y / R_vec:.3f}  (constante)"
    )
    desenhar_painel(ax, texto)


def desenhar_ratio_matematico(ax, x, y):
    texto = (
        "sin θ = cateto oposto / hipotenusa\n"
        f"       = {y:.3f} / 1 = {y:.3f}\n\n"
        "cos θ = cateto adjacente / hipotenusa\n"
        f"       = {x:.3f} / 1 = {x:.3f}\n\n"
        "São RAZÕES — não dependem do tamanho do triângulo."
    )
    desenhar_painel(ax, texto)


def desenhar_resumo_final(ax):
    dx, dy = ponto_no_circulo(THETA_DEG, R_MAX)
    texto = (
        "Em uma poligonal topográfica, conhecidos o Azimute (α) e a\n"
        "Distância (D) entre dois pontos, as coordenadas do próximo\n"
        "vértice são obtidas exatamente como acima:\n\n"
        "   ΔE = D · sin α          ΔN = D · cos α\n\n"
        f"   (aqui: α = {ALPHA_DEG:.0f}°, D = {R_MAX:.0f}  →  "
        f"ΔE = {dx:.2f}, ΔN = {dy:.2f})\n\n"
        "— a mesma relação usada em azimute() no script\n"
        "  coordenadas_quadrantes.py, só que no sentido inverso."
    )
    desenhar_painel(ax, texto, x=(X_MIN + X_MAX) / 2, y=(Y_MIN + Y_MAX) / 2,
                      ha="center", va="center", fontsize=9.6)


def desenhar_frame(ax, t):
    ax.clear()
    configurar_eixos(ax, t)

    ang = angulo_atual(t)
    R_vec = raio_atual(t)
    x, y = ponto_no_circulo(ang, R_vec)

    desenhar_arco_angulo(ax, t)
    desenhar_vetor(ax, x, y)

    if t >= t_triangle_ini:
        desenhar_triangulo(ax, x, y, R_vec, t)

    if t_ratio_ini <= t < t_pausa_ini:
        desenhar_ratio_matematico(ax, x, y)
    elif t_pausa_ini <= t < t_pausa_fim:
        desenhar_pausa_bridge(ax, t)
    elif t_bridge_ini <= t < t_grow_ini:
        texto = (
            "sin α = E / R\n"
            f"       = {x:.3f} / {R_vec:.2f} = {x / R_vec:.3f}\n\n"
            "cos α = N / R\n"
            f"       = {y:.3f} / {R_vec:.2f} = {y / R_vec:.3f}\n\n"
            "α = 90° − θ  →  mesmo ponto, novo referencial."
        )
        desenhar_painel(ax, texto)
    elif t_grow_ini <= t < t_nested_ini:
        desenhar_readout_crescimento(ax, R_vec, x, y)
    elif t_nested_ini <= t < t_final_ini:
        desenhar_leque(ax, t)
    elif t >= t_final_ini:
        desenhar_leque(ax, t, mostrar_tabela=False)
        desenhar_resumo_final(ax)


# ---------------------------------------------------------------------------
# Montagem da animação
# ---------------------------------------------------------------------------
def criar_animacao():
    """Cria uma figura/animação novas. Evita reaproveitar a mesma figura entre
    exportações com dpi diferentes (o buffer RGBA do canvas do PillowWriter fica
    com stride incorreto se a figura já tiver sido usada por outro writer/dpi,
    produzindo um GIF com um efeito de cisalhamento/distorção diagonal)."""
    fig, ax = plt.subplots(figsize=(8.4, 9.2))
    fig.suptitle("De Onde Vêm o Seno e o Cosseno: Círculo Unitário e o Triângulo Retângulo",
                 fontsize=13.5, fontweight="bold", y=0.99)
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
