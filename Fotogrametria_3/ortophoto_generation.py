"""
Animação didática: retificação diferencial (orthorectification), no estilo
do diagrama clássico usado na literatura de sensoriamento remoto/fotogrametria
(malha do MDT + centro de projeção + plano da ortoimagem, com raios numerados
1-4 ligando os três).

Processo, célula a célula (por isso "diferencial" — não é uma única
transformação global como na retificação planar simples):
  1) Pixel do MDT: a célula (X,Y) tem uma elevação Z conhecida.
  2) Parâmetros da orientação exterior: posição do centro de projeção (CP)
     — junto com a orientação interior (f), definem a colinearidade entre
     o ponto no terreno, o CP e o ponto na imagem.
  3) Na imagem, um valor de brilho/cor é determinado por reamostragem dos
     pixels ao redor de (x,y).
  4) A altura (1), a orientação exterior (2) e o valor de brilho (3) juntos
     dão a localização equivalente — e o valor — na ortoimagem de saída (4).

Esse ciclo se repete para cada célula da grade de saída: é a retificação
diferencial de uma única imagem, usando o MDT disponível.

Requer o binário `ffmpeg` no PATH: exporta .mp4 e gera .gif via paleta
otimizada (mesma abordagem de geometria_fotogrametrica.py).
"""

import math

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUTPUT_BASENAME = "ortophoto_generation"

# ---------------------------------------------------------------------------
# Parâmetros globais de tempo
# ---------------------------------------------------------------------------
FPS = 15

DUR_MESH    = 1.8   # malha do MDT aparece
DUR_CAMERA  = 2.0   # CP + plano da ortoimagem aparecem
DUR_P1      = 6.5   # ponto 1: passo a passo completo (com legenda surgindo)
DUR_P2      = 3.5   # ponto 2: mais rápido (legenda já visível)
DUR_P3      = 3.0   # ponto 3
DUR_P4      = 3.0   # ponto 4
DUR_SWEEP   = 4.5   # muitos pontos rápidos: repete-se célula a célula
DUR_RESUMO  = 4.5   # nota final + fórmula + fontes

# ---------------------------------------------------------------------------
# Parâmetros geométricos (unidades arbitrárias, exageradas para visualização)
# ---------------------------------------------------------------------------
GX0, GX1 = -8.0, 8.0
GY0, GY1 = -5.5, 5.5

H_VOO = 11.0                       # altura do centro de projeção
CP = np.array([0.0, 0.3, H_VOO])   # centro de projeção (levemente descentrado)

ORTHO_Z = -3.0                     # nível do plano da ortoimagem (saída)
IMG_OFFSET = 1.4                   # altura da "imagem" abaixo do CP (só visual)

# Relevo: dois morros suaves (MDT sintético)
B1_XC, B1_YC, B1_AMP, B1_SIG = 4.0, 2.0, 4.2, 2.2
B2_XC, B2_YC, B2_AMP, B2_SIG = -3.2, -2.3, 2.6, 2.4
Z_BASE = 0.0

NX_MESH, NY_MESH = 24, 18

# Pontos de exemplo, com passo a passo completo (na ordem em que aparecem)
PONTOS_EXEMPLO = [
    ("P1", -5.2, -3.2),
    ("P2", B1_XC, B1_YC),
    ("P3", 1.0, -3.6),
    ("P4", -4.6, 3.2),
]

# ---------------------------------------------------------------------------
# Paleta de cores
# ---------------------------------------------------------------------------
COR_MDT_LINHA   = "#4A4A4A"
COR_CAMERA      = "#1F6FEB"
COR_IMG_PLANO   = "#2ECC71"
COR_ORTHO_PLANO = "#1F6FEB"
COR_RAIO_1      = "#C0392B"   # terreno -> CP (colinearidade)
COR_RAIO_2      = "#1F6FEB"   # projeção ortogonal (vertical) -> ortoimagem
COR_DESTAQUE    = "#D4AC0D"   # anéis dourados (pontos 2 e 3, como na referência)
COR_TEXTO       = "#1A1A1A"
COR_PAINEL_BORDA = "#333333"
COR_PONTO_ORTO  = "#5DADE2"

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------------------
# Geometria
# ---------------------------------------------------------------------------
def dtm(X, Y):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    h1 = B1_AMP * np.exp(-(((X - B1_XC) ** 2 + (Y - B1_YC) ** 2)) / (2 * B1_SIG ** 2))
    h2 = B2_AMP * np.exp(-(((X - B2_XC) ** 2 + (Y - B2_YC) ** 2)) / (2 * B2_SIG ** 2))
    return Z_BASE + h1 + h2


def ponto_no_raio_na_altura(ground_pt, z_alvo):
    """Ponto sobre o segmento ground_pt->CP na altura Z = z_alvo (usado para
    posicionar o cruzamento do raio com o 'plano da imagem', perto do CP)."""
    gz = ground_pt[2]
    denom = CP[2] - gz
    u = 0.0 if abs(denom) < 1e-9 else (z_alvo - gz) / denom
    u = max(0.0, min(1.0, u))
    return ground_pt + u * (CP - ground_pt)


def _ease(frac):
    frac = max(0.0, min(1.0, frac))
    if frac < 0.5:
        return 4 * frac * frac * frac
    return 1.0 - (-2 * frac + 2) ** 3 / 2


def _clamp01(v):
    return max(0.0, min(1.0, v))


# Malha do MDT (wireframe)
_XS_MESH = np.linspace(GX0, GX1, NX_MESH)
_YS_MESH = np.linspace(GY0, GY1, NY_MESH)
DTM_MESH_X, DTM_MESH_Y = np.meshgrid(_XS_MESH, _YS_MESH)
DTM_MESH_Z = dtm(DTM_MESH_X, DTM_MESH_Y)

# Pontos extras para a "varredura" (sugerindo repetição célula a célula)
_rng = np.random.default_rng(7)
_SWEEP_X = _rng.uniform(GX0 + 0.8, GX1 - 0.8, 26)
_SWEEP_Y = _rng.uniform(GY0 + 0.8, GY1 - 0.8, 26)


# ---------------------------------------------------------------------------
# Linha do tempo
# ---------------------------------------------------------------------------
t_mesh_fim = DUR_MESH
t_camera_ini = t_mesh_fim
t_camera_fim = t_camera_ini + DUR_CAMERA

t_p1_ini = t_camera_fim
t_p1_fim = t_p1_ini + DUR_P1
t_p2_ini = t_p1_fim
t_p2_fim = t_p2_ini + DUR_P2
t_p3_ini = t_p2_fim
t_p3_fim = t_p3_ini + DUR_P3
t_p4_ini = t_p3_fim
t_p4_fim = t_p4_ini + DUR_P4

t_sweep_ini = t_p4_fim
t_sweep_fim = t_sweep_ini + DUR_SWEEP

t_resumo_ini = t_sweep_fim
t_fim = t_resumo_ini + DUR_RESUMO

TOTAL_FRAMES = int(math.ceil(t_fim * FPS))

VIEW_ELEV, VIEW_AZIM = 22, -58

LEGENDA = [
    "1. Pixel no MDT (elevação Z\n    conhecida em cada X,Y)",
    "2. Colinearidade (vermelho):\n    terreno → CP, usando a\n    orientação exterior",
    "3. Na imagem, um valor de\n    brilho/cor é obtido por\n    reamostragem dos pixels\n    ao redor de (x,y)",
    "4. Projeção ORTOGONAL (azul,\n    vertical): o mesmo (X,Y) desce\n    reto até a ortoimagem, levando\n    o valor de (3)",
]


def etapa_titulo(t):
    if t < t_mesh_fim:
        return "O MDT: a superfície do terreno, célula a célula"
    if t < t_camera_fim:
        return "O centro de projeção (CP) e a ortoimagem de saída"
    if t < t_p1_fim:
        return "Retificação diferencial — passo a passo (ponto 1)"
    if t < t_p4_fim:
        return "O mesmo processo, célula a célula"
    if t < t_sweep_fim:
        return "Repete-se para cada célula do MDT / da ortoimagem"
    return "Resumo: por que é 'diferencial'"


# ---------------------------------------------------------------------------
# Desenho
# ---------------------------------------------------------------------------
def desenhar_mesh(ax, frac=1.0):
    n_linhas = max(1, int(frac * NY_MESH))
    ax.plot_wireframe(DTM_MESH_X[:n_linhas], DTM_MESH_Y[:n_linhas], DTM_MESH_Z[:n_linhas],
                       color=COR_MDT_LINHA, linewidth=0.6, alpha=0.75, zorder=2)


def desenhar_camera(ax):
    img_z = CP[2] - IMG_OFFSET
    meio = 0.9
    cantos = [
        (CP[0] - meio, CP[1] - meio * 0.6, img_z),
        (CP[0] + meio, CP[1] - meio * 0.4, img_z),
        (CP[0] + meio * 0.8, CP[1] + meio * 0.7, img_z),
        (CP[0] - meio * 1.1, CP[1] + meio * 0.5, img_z),
    ]
    poly = Poly3DCollection([cantos], alpha=0.75, facecolor=COR_IMG_PLANO,
                             edgecolor="#1E8449", linewidths=1.0, zorder=15)
    ax.add_collection3d(poly)

    ax.scatter([CP[0]], [CP[1]], [CP[2]], s=90, color=COR_CAMERA, marker="o",
               edgecolors="black", linewidths=0.8, zorder=17, depthshade=False)
    ax.scatter([CP[0]], [CP[1]], [CP[2]], s=420, facecolors="none",
               edgecolors=COR_DESTAQUE, linewidths=2.0, zorder=16, depthshade=False)
    _rotulo_numero(ax, CP[0], CP[1], CP[2] + 0.55, "2")


def desenhar_ortho_plano(ax, alpha=0.16):
    verts = [(GX0 - 1.0, GY0 - 1.0, ORTHO_Z), (GX1 + 1.0, GY0 - 1.0, ORTHO_Z),
             (GX1 + 1.0, GY1 + 1.0, ORTHO_Z), (GX0 - 1.0, GY1 + 1.0, ORTHO_Z)]
    poly = Poly3DCollection([verts], alpha=alpha, facecolor=COR_ORTHO_PLANO,
                             edgecolor=COR_ORTHO_PLANO, linewidths=1.3, zorder=1)
    ax.add_collection3d(poly)
    ax.text(GX0 - 0.8, GY1 + 0.8, ORTHO_Z, "Ortoimagem (grade vazia, projeção ortogonal)", fontsize=8,
            color=COR_ORTHO_PLANO, style="italic", zorder=3)


def _rotulo_numero(ax, x, y, z, numero, cor="black"):
    ax.text(x, y, z, numero, fontsize=8.5, color=cor, fontweight="bold",
            ha="center", va="center", zorder=25,
            bbox=dict(boxstyle="circle,pad=0.18", facecolor="white",
                      edgecolor="black", linewidth=0.8, alpha=0.95))


def desenhar_raio(ax, X, Y, fase=4, numerar=False, alpha=1.0):
    """Desenha o raio completo (ou parcial, conforme `fase`) para o ponto
    (X, Y): 1) ponto no MDT; 2) raio terreno->CP (colinearidade);
    3) cruzamento com a imagem; 4) raio ->ortoimagem (localização final)."""
    Z = float(dtm(np.array([X]), np.array([Y]))[0])
    ground = np.array([X, Y, Z])

    if fase >= 1:
        ax.scatter([X], [Y], [Z], s=55, color=COR_RAIO_1, edgecolors="black",
                   linewidths=0.6, zorder=14, alpha=alpha, depthshade=False)
        if numerar:
            _rotulo_numero(ax, X, Y, Z + 0.5, "1")

    if fase >= 2:
        ax.plot([X, CP[0]], [Y, CP[1]], [Z, CP[2]], color=COR_RAIO_1,
                linewidth=1.3, alpha=0.75 * alpha, zorder=10)

    p3 = None
    if fase >= 3:
        p3 = ponto_no_raio_na_altura(ground, CP[2] - IMG_OFFSET * 0.55)
        ax.scatter([p3[0]], [p3[1]], [p3[2]], s=48, color=COR_RAIO_1,
                   edgecolors="black", linewidths=0.5, zorder=18, alpha=alpha,
                   depthshade=False)
        if numerar:
            ax.scatter([p3[0]], [p3[1]], [p3[2]], s=280, facecolors="none",
                       edgecolors=COR_DESTAQUE, linewidths=1.8, zorder=17,
                       depthshade=False)
            _rotulo_numero(ax, p3[0], p3[1], p3[2] + 0.4, "3")

    if fase >= 4:
        # Projeção ORTOGONAL (vertical): mesmo (X,Y) do ponto no MDT, caindo
        # reto até a ortoimagem — é isso que torna a ortoimagem "orto".
        pouso = np.array([X, Y, ORTHO_Z])
        ax.plot([X, pouso[0]], [Y, pouso[1]], [Z, pouso[2]],
                color=COR_RAIO_2, linewidth=1.3, linestyle="--",
                alpha=0.75 * alpha, zorder=10)
        ax.scatter([pouso[0]], [pouso[1]], [pouso[2]], s=60, color=COR_RAIO_2,
                   marker="v", edgecolors="black", linewidths=0.6, zorder=14,
                   alpha=alpha, depthshade=False)
        if numerar:
            _rotulo_numero(ax, pouso[0], pouso[1], pouso[2] - 0.55, "4")


def configurar_eixos_3d(ax):
    ax.set_xlim(GX0 - 1.0, GX1 + 5.5)
    ax.set_ylim(GY0 - 1.0, GY1 + 1.0)
    ax.set_zlim(ORTHO_Z - 0.5, H_VOO + 1.5)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    ax.set_box_aspect([1.55, 1.0, 1.35], zoom=1.32)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("none")
    ax.yaxis.pane.set_edgecolor("none")
    ax.zaxis.pane.set_edgecolor("none")
    ax.grid(False)
    ax.set_axis_off()


def desenhar_legenda(fig, n_linhas):
    if not hasattr(desenhar_legenda, "_artist"):
        desenhar_legenda._artist = fig.text(
            0.70, 0.72, "", ha="left", va="top", fontsize=10.5, color=COR_TEXTO,
            linespacing=1.6, zorder=30,
        )
    texto = "\n\n".join(LEGENDA[:n_linhas])
    desenhar_legenda._artist.set_text(texto)


def desenhar_painel_rodape(fig):
    if not hasattr(desenhar_painel_rodape, "_artist"):
        desenhar_painel_rodape._artist = fig.text(
            0.02, 0.03,
            "Retificação diferencial: cada célula é corrigida com sua\n"
            "própria elevação (Z do MDT) — por isso não é uma única\n"
            "transformação global, como na retificação planar simples.",
            ha="left", va="bottom", fontsize=8.5, color=COR_TEXTO, style="italic",
        )


# ---------------------------------------------------------------------------
# Composição de cada frame
# ---------------------------------------------------------------------------
def desenhar_frame(fig, ax3d, t):
    ax3d.clear()
    configurar_eixos_3d(ax3d)

    if getattr(desenhar_frame, "_fig_ref", None) is not fig:
        desenhar_frame._titulo_artist = fig.text(
            0.5, 0.95, "", ha="center", va="top", fontsize=14,
            fontweight="bold", color=COR_TEXTO, zorder=30,
        )
        desenhar_frame._fig_ref = fig
    desenhar_frame._titulo_artist.set_text(etapa_titulo(t))

    frac_mesh = _ease(_clamp01(t / DUR_MESH))
    desenhar_mesh(ax3d, frac=max(0.08, frac_mesh))

    if t < t_camera_ini:
        return

    desenhar_ortho_plano(ax3d)
    desenhar_camera(ax3d)

    n_legenda = 0

    # --- Ponto 1: passo a passo completo, com legenda surgindo linha a linha ---
    if t_p1_ini <= t < t_p2_ini:
        frac = _clamp01((t - t_p1_ini) / DUR_P1)
        fase = min(4, int(frac * 5))
        n_legenda = fase
        X1, Y1 = PONTOS_EXEMPLO[0][1], PONTOS_EXEMPLO[0][2]
        desenhar_raio(ax3d, X1, Y1, fase=fase, numerar=True)
    elif t >= t_p2_ini:
        n_legenda = 4
        X1, Y1 = PONTOS_EXEMPLO[0][1], PONTOS_EXEMPLO[0][2]
        desenhar_raio(ax3d, X1, Y1, fase=4, numerar=False)

    desenhar_legenda(fig, n_legenda)

    # --- Pontos 2-4: mesmo processo, mais rápido, sem re-numerar ---
    pontos_intervalos = [
        (PONTOS_EXEMPLO[1], t_p2_ini, t_p3_ini),
        (PONTOS_EXEMPLO[2], t_p3_ini, t_p4_ini),
        (PONTOS_EXEMPLO[3], t_p4_ini, t_sweep_ini),
    ]
    for (nome, X, Y), ini, prox in pontos_intervalos:
        if t < ini:
            continue
        dur = prox - ini
        frac = _clamp01((t - ini) / max(0.6, dur * 0.5))
        fase = min(4, int(frac * 5))
        desenhar_raio(ax3d, X, Y, fase=fase, numerar=False)

    # já concluídos permanecem visíveis
    if t >= t_p3_ini:
        desenhar_raio(ax3d, PONTOS_EXEMPLO[1][1], PONTOS_EXEMPLO[1][2], fase=4)
    if t >= t_p4_ini:
        desenhar_raio(ax3d, PONTOS_EXEMPLO[2][1], PONTOS_EXEMPLO[2][2], fase=4)

    # --- Varredura: muitos pontos rápidos, sugerindo repetição célula a célula ---
    if t >= t_sweep_ini:
        for (_, X, Y) in PONTOS_EXEMPLO[1:]:
            desenhar_raio(ax3d, X, Y, fase=4)
        frac = _ease(_clamp01((t - t_sweep_ini) / DUR_SWEEP))
        n_sweep = int(frac * len(_SWEEP_X))
        for i in range(n_sweep):
            desenhar_raio(ax3d, _SWEEP_X[i], _SWEEP_Y[i], fase=4, alpha=0.35)

    if t_sweep_ini <= t < t_resumo_ini:
        desenhar_painel(
            ax3d,
            "O mesmo ciclo (1→2→3→4) se\n"
            "repete para cada célula da\n"
            "grade — do MDT à ortoimagem.",
            fontsize=9.2,
        )

    # --- Resumo final ---
    if t >= t_resumo_ini:
        for (_, X, Y) in PONTOS_EXEMPLO[1:]:
            desenhar_raio(ax3d, X, Y, fase=4)
        for i in range(len(_SWEEP_X)):
            desenhar_raio(ax3d, _SWEEP_X[i], _SWEEP_Y[i], fase=4, alpha=0.35)
        desenhar_painel_rodape(fig)
        desenhar_painel(
            ax3d,
            "x = f·(X−X0)/(Z0−Z)\ny = f·(Y−Y0)/(Z0−Z)\n"
            "(colinearidade; forma geral inclui\na rotação da orientação exterior)\n\n"
            "Fontes: Wolf & Dewitt, Elements of\n"
            "Photogrammetry; Kraus, Photogrammetry;\n"
            "ISPRS Congress Proc. XXXIII (2004),\n"
            "'Digital Orthophoto Generation'.",
            x=0.02, y=0.34, ha="left", fontsize=7.8, is_3d=False if False else True,
        )


def desenhar_painel(ax, texto, x=0.99, y=0.30, fontsize=8.6, ha="right", va="top",
                     is_3d=True):
    kwargs = dict(ha=ha, va=va, fontsize=fontsize, color=COR_TEXTO,
                  family="monospace", zorder=20,
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                            edgecolor=COR_PAINEL_BORDA, linewidth=1.0, alpha=0.94))
    if is_3d:
        ax.text2D(x, y, texto, transform=ax.transAxes, **kwargs)
    else:
        ax.text(x, y, texto, transform=ax.transAxes, **kwargs)


# ---------------------------------------------------------------------------
# Montagem da animação
# ---------------------------------------------------------------------------
def criar_animacao():
    fig = plt.figure(figsize=(12.5, 7.8))
    ax3d = fig.add_axes([0.0, 0.0, 0.68, 1.0], projection="3d")

    def update(frame):
        t = frame / FPS
        desenhar_frame(fig, ax3d, t)
        return []

    anim = animation.FuncAnimation(fig, update, frames=TOTAL_FRAMES, interval=1000 / FPS)
    return fig, anim


def exportar_gif_via_ffmpeg(mp4_path, gif_path, fps=12, largura=820):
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
    writer_mp4 = animation.FFMpegWriter(fps=FPS, bitrate=3200)
    anim_mp4.save(f"{OUTPUT_BASENAME}.mp4", writer=writer_mp4, dpi=130)
    plt.close(fig_mp4)
    print(f"Animação salva em {OUTPUT_BASENAME}.mp4")

    exportar_gif_via_ffmpeg(f"{OUTPUT_BASENAME}.mp4", f"{OUTPUT_BASENAME}.gif")
    print(f"Animação salva em {OUTPUT_BASENAME}.gif")
