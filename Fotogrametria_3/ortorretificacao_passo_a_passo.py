"""
Animação didática: ortorretificação com dados reais, passo a passo.

Esta animação percorre, com os dados de verdade do diretório
`ortorretification_kit/`, exatamente o que faz o script MATLAB
`ortorretification_kit/ortorretificação.m`:

  1) ENTRADAS  — a imagem original (imagem.tif, 650 × 650 px, geometria de
     projeção central) e o MDS (MDS.tif, 500 × 500 células de 0,7 m), este
     último georreferenciado pelo arquivo de mundo MDS.tfw, que fornece a
     origem (E0, N0) e a resolução da grade.

  2) PONTOS DE APOIO — 30 pontos medidos nos dois espaços: no terreno
     (E, N, Z) e na imagem (coluna c, linha l). Eles vêm aos pares (base e
     topo de cada edifício) para amarrar o modelo também em Z.

  3) AJUSTE — a matriz `Terreno` vira B (4 × 30) e a matriz `Imagem` vira
     A (4 × 30); o script resolve A = X · B por mínimos quadrados:

            X = A · Bᵀ · (B · Bᵀ)⁻¹

     X é uma transformação linear 3D → 2D (uma aproximação da colinearidade,
     sem orientação exterior explícita). As duas primeiras linhas de X dão
     a coluna e a linha na imagem em função de (E, N, Z).

  4) RESÍDUOS E VERIFICAÇÃO — `Residuo = X·B − A` nos próprios pontos de
     apoio e `Residuo2 = X·Terr_Verif − Imag_Verif` em 5 pontos
     independentes, que não entraram no ajuste.

  5) O LAÇO CÉLULA A CÉLULA (retificação diferencial, método indireto) —
     para cada célula (i, j) da grade de saída:

            E = E0 + (j·resol) − resol          (do .tfw)
            N = N0 − (i·resol) + resol          (do .tfw)
            Z = MDS(i, j) + 700                 (altitude daquela célula)
            [c, l]ᵀ = X · [E, N, Z, 1]ᵀ         (onde cair na imagem)
            valor = reamostragem bilinear em (c, l)   (aux1, aux2, aux3)
            Orto(i, j) = valor

     É o próprio Z de cada célula que corrige o deslocamento devido ao
     relevo — por isso "retificação diferencial", e não uma única
     transformação global.

  6) COMPARAÇÃO — o mesmo laço rodado com Z constante (como se não houvesse
     MDS) mostra, no zoom de um edifício alto, o quanto o relevo desloca.

  7) SAÍDA — orto-Colorida.tif, com o mesmo .tfw do MDS: a ortoimagem nasce
     já na grade E, N.

Observações didáticas honestas sobre o script original:
  • MDS.tif é um modelo de SUPERFÍCIE (inclui edifícios e árvores), então o
    resultado é uma "orto verdadeira": os telhados voltam para a posição
    planimétrica correta, mas aparecem oclusões (arraste/duplicação) atrás
    dos prédios, porque a imagem não enxerga o que está escondido.
  • A ortoimagem calculada aqui, em ponto flutuante, reproduz o
    orto.tif do kit com diferença máxima de 2 níveis de cinza (o MATLAB
    arredonda para uint8 a cada produto da interpolação bilinear).

Requer o binário `ffmpeg` no PATH: exporta .mp4 e gera .gif via paleta
otimizada (mesma abordagem de geometria_fotogrametrica.py).
"""

import math
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

AQUI = Path(__file__).resolve().parent
KIT = AQUI / "ortorretification_kit"
OUTPUT_BASENAME = "ortorretificacao_passo_a_passo"

# ---------------------------------------------------------------------------
# Parâmetros globais de tempo
# ---------------------------------------------------------------------------
FPS = 15

DUR_IMG      = 1.6   # a imagem original entra em cena
DUR_MDS      = 2.0   # o MDS + o arquivo de mundo (.tfw)
DUR_GRADE    = 1.4   # a grade de saída, ainda vazia
DUR_PONTOS   = 4.0   # os 30 pontos de apoio, aos pares
DUR_AJUSTE   = 4.6   # X = A·Bᵀ·(B·Bᵀ)⁻¹
DUR_RESIDUOS = 2.8   # Residuo = X·B − A
DUR_VERIF    = 3.0   # 5 pontos independentes
DUR_CELULAS  = 7.8   # três células passo a passo
DUR_VARRED   = 6.6   # o laço completo, 250 000 células
DUR_COMPARA  = 4.8   # com MDS × Z constante
DUR_RESUMO   = 4.6   # resumo e saída

# ---------------------------------------------------------------------------
# Dados do script MATLAB (transcritos literalmente)
# ---------------------------------------------------------------------------
# Terreno: E, N, Z, 1
TERRENO = np.array([
    [677810.15, 7184021.15, 908.00, 1], [677810.15, 7184020.45, 934.00, 1],
    [677868.95, 7184045.65, 910.00, 1], [677868.95, 7184044.95, 918.00, 1],
    [677903.25, 7184030.95, 909.00, 1], [677903.25, 7184030.25, 916.00, 1],
    [677819.25, 7183977.05, 907.00, 1], [677818.55, 7183976.35, 920.00, 1],
    [677623.95, 7184044.95, 905.00, 1], [677623.25, 7184044.25, 914.00, 1],
    [677611.35, 7184016.95, 907.00, 1], [677610.65, 7184016.25, 912.00, 1],
    [677664.55, 7183959.55, 909.00, 1], [677663.85, 7183958.85, 915.00, 1],
    [677595.95, 7183917.55, 913.00, 1], [677595.95, 7183916.85, 918.00, 1],
    [677816.45, 7183921.75, 908.00, 1], [677815.75, 7183921.05, 917.00, 1],
    [677623.95, 7183873.45, 911.00, 1], [677623.95, 7183872.75, 919.00, 1],
    [677773.05, 7183869.25, 910.00, 1], [677772.35, 7183868.55, 918.00, 1],
    [677785.65, 7183848.25, 910.00, 1], [677784.95, 7183847.55, 920.00, 1],
    [677742.25, 7183839.14, 911.00, 1], [677742.25, 7183838.45, 919.00, 1],
    [677754.85, 7183817.45, 911.00, 1], [677754.15, 7183816.75, 921.00, 1],
    [677752.75, 7183774.75, 912.00, 1], [677752.05, 7183774.05, 921.00, 1],
], dtype=float)

# Imagem: coluna (c), linha (l), 0, 1
IMAGEM = np.array([
    [413, 168, 0, 1], [403, 185, 0, 1], [497, 134, 0, 1], [493, 140, 0, 1],
    [546, 154, 0, 1], [542, 160, 0, 1], [427, 230, 0, 1], [421, 240, 0, 1],
    [148, 132, 0, 1], [143, 139, 0, 1], [130, 173, 0, 1], [126, 178, 0, 1],
    [205, 256, 0, 1], [201, 262, 0, 1], [106, 319, 0, 1], [104, 324, 0, 1],
    [423, 309, 0, 1], [417, 316, 0, 1], [146, 382, 0, 1], [143, 388, 0, 1],
    [359, 386, 0, 1], [355, 392, 0, 1], [377, 417, 0, 1], [372, 424, 0, 1],
    [316, 430, 0, 1], [311, 436, 0, 1], [333, 462, 0, 1], [328, 469, 0, 1],
    [330, 524, 0, 1], [326, 530, 0, 1],
], dtype=float)

# Pontos de verificação (não entram no ajuste)
TERR_VERIF = np.array([
    [677685.55, 7183933.65, 918, 1], [677731.75, 7184035.15, 935, 1],
    [677780.05, 7183837.05, 920, 1], [677740.15, 7183831.45, 918, 1],
    [677618.35, 7184032.35, 914, 1],
], dtype=float)

IMAG_VERIF = np.array([
    [231, 299, 0, 1], [290, 165, 0, 1], [365, 439, 0, 1],
    [309, 446, 0, 1], [137, 155, 0, 1],
], dtype=float)

# Arquivo de mundo (MDS.tfw) e constante de altitude do script
RESOL = 0.7
E0 = 677586.51999283012000
N0 = 7184119.70001174700000
Z_OFFSET = 700.0                     # DEM(i,j) + 700, como no script

# Células usadas nos exemplos passo a passo (índices 0-based do numpy)
CELULAS_EXEMPLO = [
    (117, 235, "prédio alto"),
    (255, 135, "chão aberto"),
    (330, 220, "prédio médio"),
]

# Janela do zoom comparativo (com MDS × Z constante), em células da orto
ZOOM_LIN, ZOOM_COL, ZOOM_TAM = 62, 172, 165

# Altitude usada na versão "sem MDS" (plano médio do terreno)
Z_PLANO = 908.0

# ---------------------------------------------------------------------------
# Paleta de cores
# ---------------------------------------------------------------------------
COR_TEXTO        = "#1A1A1A"
COR_PAINEL_BORDA = "#333333"
COR_APOIO        = "#E74C3C"   # pontos de apoio
COR_APOIO_ESC    = "#922B21"
COR_VERIF        = "#8E44AD"   # pontos de verificação
COR_RESIDUO      = "#D68910"   # vetores de resíduo
COR_CELULA       = "#1F6FEB"   # célula corrente do laço
COR_AMOSTRA      = "#C0392B"   # posição amostrada na imagem
COR_SEM_MDS      = "#7F8C8D"   # o "fantasma" sem MDS
COR_FOOTPRINT    = "#16A085"   # recorte da imagem usado pela orto
COR_GRADE        = "#9AA0A6"
COR_DESTAQUE     = "#D4AC0D"

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------------------
# Cálculo: tudo o que o script MATLAB faz, feito uma vez antes de animar
# ---------------------------------------------------------------------------
def ajustar_transformacao(terreno, imagem):
    """X = A·Bᵀ·(B·Bᵀ)⁻¹ — mínimos quadrados, exatamente como no script."""
    B = terreno.T
    A = imagem.T
    return A @ B.T @ np.linalg.inv(B @ B.T)


X = ajustar_transformacao(TERRENO, IMAGEM)
RESIDUO = (X @ TERRENO.T) - IMAGEM.T          # 4 × 30
RESIDUO2 = (X @ TERR_VERIF.T) - IMAG_VERIF.T  # 4 × 5

EMQ_APOIO = float(np.sqrt((RESIDUO[:2] ** 2).sum(axis=0).mean()))
EMQ_VERIF = float(np.sqrt((RESIDUO2[:2] ** 2).sum(axis=0).mean()))
MAIOR_RESIDUO = float(np.hypot(RESIDUO[0], RESIDUO[1]).max())

IMG_SRC = np.asarray(Image.open(KIT / "imagem.tif"))          # 650 × 650 × 3
MDS = np.asarray(Image.open(KIT / "MDS.tif")).astype(float)   # 500 × 500
Z_MDS = MDS + Z_OFFSET
MD, ND = MDS.shape
MR, NR = IMG_SRC.shape[0], IMG_SRC.shape[1]

# Grade de saída: E e N de cada célula, a partir do arquivo de mundo.
# No script (MATLAB, 1-based): E = E0 + j·resol − resol ; N = N0 − i·resol + resol.
_J0 = np.arange(ND)          # j − 1
_I0 = np.arange(MD)          # i − 1
GRADE_E, GRADE_N = np.meshgrid(E0 + _J0 * RESOL, N0 - _I0 * RESOL)


def projetar(E, N, Z):
    """(E, N, Z) → (coluna, linha) na imagem original, via X."""
    c = X[0, 0] * E + X[0, 1] * N + X[0, 2] * Z + X[0, 3]
    l = X[1, 0] * E + X[1, 1] * N + X[1, 2] * Z + X[1, 3]
    return c, l


def ortorretificar(Z):
    """Roda o laço do script de forma vetorizada. Devolve (orto, col, lin)."""
    col, lin = projetar(GRADE_E, GRADE_N, Z)
    c = np.floor(col).astype(int)
    l = np.floor(lin).astype(int)
    dc = (col - c)[..., None]
    dl = (lin - l)[..., None]

    dentro = (c >= 0) & (c + 1 < NR) & (l >= 0) & (l + 1 < MR)
    cc = np.clip(c, 0, NR - 2)
    ll = np.clip(l, 0, MR - 2)

    fonte = IMG_SRC.astype(float)
    aux1 = dc * fonte[ll, cc + 1] + (1 - dc) * fonte[ll, cc]
    aux2 = dc * fonte[ll + 1, cc + 1] + (1 - dc) * fonte[ll + 1, cc]
    aux3 = np.round(dl * aux2 + (1 - dl) * aux1)

    orto = np.zeros((MD, ND, 3))
    orto[dentro] = aux3[dentro]
    return orto.astype(np.uint8), col, lin


ORTO, COL_ORTO, LIN_ORTO = ortorretificar(Z_MDS)
ORTO_PLANA, _, _ = ortorretificar(np.full((MD, ND), Z_PLANO))

# Recorte da imagem original efetivamente usado pela ortoimagem
_borda_i = np.r_[np.zeros(ND, int), np.arange(MD), np.full(ND, MD - 1), np.arange(MD)[::-1]]
_borda_j = np.r_[np.arange(ND), np.full(MD, ND - 1), np.arange(ND)[::-1], np.zeros(MD, int)]
FOOT_C = COL_ORTO[_borda_i, _borda_j]
FOOT_L = LIN_ORTO[_borda_i, _borda_j]


def terreno_para_celula(E, N):
    """Coordenadas de terreno → índices (0-based) na grade do MDS / da orto."""
    return (N0 - N) / RESOL, (E - E0) / RESOL


APOIO_LIN, APOIO_COL = terreno_para_celula(TERRENO[:, 0], TERRENO[:, 1])
VERIF_LIN, VERIF_COL = terreno_para_celula(TERR_VERIF[:, 0], TERR_VERIF[:, 1])


# ---------------------------------------------------------------------------
# Linha do tempo
# ---------------------------------------------------------------------------
def _acumular(duracoes):
    t, marcos = 0.0, []
    for d in duracoes:
        marcos.append((t, t + d))
        t += d
    return marcos, t


(
    (T_IMG_INI, T_IMG_FIM),
    (T_MDS_INI, T_MDS_FIM),
    (T_GRADE_INI, T_GRADE_FIM),
    (T_PONTOS_INI, T_PONTOS_FIM),
    (T_AJUSTE_INI, T_AJUSTE_FIM),
    (T_RES_INI, T_RES_FIM),
    (T_VERIF_INI, T_VERIF_FIM),
    (T_CEL_INI, T_CEL_FIM),
    (T_VAR_INI, T_VAR_FIM),
    (T_CMP_INI, T_CMP_FIM),
    (T_RESUMO_INI, T_FIM),
), T_TOTAL = _acumular([
    DUR_IMG, DUR_MDS, DUR_GRADE, DUR_PONTOS, DUR_AJUSTE, DUR_RESIDUOS,
    DUR_VERIF, DUR_CELULAS, DUR_VARRED, DUR_COMPARA, DUR_RESUMO,
])

TOTAL_FRAMES = int(math.ceil(T_TOTAL * FPS))


def etapa_titulo(t):
    if t < T_IMG_FIM:
        return "1. A imagem original — geometria de projeção central"
    if t < T_MDS_FIM:
        return "2. O MDS e o arquivo de mundo (.tfw): cada célula tem seu Z"
    if t < T_GRADE_FIM:
        return "3. A grade de saída: mesma malha E, N do MDS — ainda vazia"
    if t < T_PONTOS_FIM:
        return "4. Os 30 pontos de apoio: terreno (E, N, Z) ↔ imagem (c, l)"
    if t < T_AJUSTE_FIM:
        return "5. Ajuste por mínimos quadrados:  X = A · Bᵀ · (B · Bᵀ)⁻¹"
    if t < T_RES_FIM:
        return "6. Resíduos nos pontos de apoio:  Resíduo = X · B − A"
    if t < T_VERIF_FIM:
        return "7. Verificação com 5 pontos independentes do ajuste"
    if t < T_CEL_FIM:
        return "8. O laço, célula a célula: E, N → Z → (c, l) → reamostragem"
    if t < T_VAR_FIM:
        return "9. O laço completo: 500 × 500 = 250 000 células"
    if t < T_CMP_FIM:
        return "10. Por que o MDS importa: com Z do MDS × com Z constante"
    return "11. Resultado: orto-Colorida.tif, já na grade E, N"


# ---------------------------------------------------------------------------
# Utilidades de animação
# ---------------------------------------------------------------------------
def _ease(frac):
    frac = _clamp01(frac)
    if frac < 0.5:
        return 4 * frac ** 3
    return 1.0 - (-2 * frac + 2) ** 3 / 2


def _clamp01(v):
    return max(0.0, min(1.0, v))


def _br(valor, casas=2):
    """Número no formato brasileiro: 1.234,56."""
    texto = f"{valor:,.{casas}f}"
    return texto.replace(",", "\u00a0").replace(".", ",").replace("\u00a0", ".")


def _br_sinal(valor, casas=2, largura=0):
    """Como _br, mas sempre com sinal — para tabelas de resíduo."""
    texto = ("+" if valor >= 0 else "\u2212") + _br(abs(valor), casas)
    return texto.rjust(largura)


# ---------------------------------------------------------------------------
# Figura e artistas persistentes
# ---------------------------------------------------------------------------
FIG = plt.figure(figsize=(12.8, 7.2))

_PAINEL_Y, _PAINEL_H = 0.385, 0.47
_PAINEL_W = 0.2644
_PAINEL_X = [0.0615, 0.3679, 0.6743]

AX_IMG = FIG.add_axes([_PAINEL_X[0], _PAINEL_Y, _PAINEL_W, _PAINEL_H])
AX_MDS = FIG.add_axes([_PAINEL_X[1], _PAINEL_Y, _PAINEL_W, _PAINEL_H])
AX_ORTO = FIG.add_axes([_PAINEL_X[2], _PAINEL_Y, _PAINEL_W, _PAINEL_H])
AX_CBAR = FIG.add_axes([_PAINEL_X[1] + 0.03, 0.338, _PAINEL_W - 0.06, 0.015])

AX_Z1 = FIG.add_axes([0.062, 0.045, 0.1322, 0.235])
AX_Z2 = FIG.add_axes([0.225, 0.045, 0.1322, 0.235])
AX_Z3 = FIG.add_axes([0.388, 0.045, 0.1322, 0.235])

IM_SRC = AX_IMG.imshow(IMG_SRC, interpolation="nearest")
IM_MDS = AX_MDS.imshow(Z_MDS, cmap="terrain", interpolation="nearest")
_CB = FIG.colorbar(IM_MDS, cax=AX_CBAR, orientation="horizontal")
_CB.ax.tick_params(labelsize=7, length=2, pad=1)
_CB.set_label("Z = MDS + 700  (m)", fontsize=7.5, labelpad=1)

# A ortoimagem nasce transparente e vai sendo "preenchida" célula a célula
ORTO_RGBA = np.zeros((MD, ND, 4), dtype=np.uint8)
ORTO_RGBA[..., :3] = ORTO
IM_ORTO = AX_ORTO.imshow(ORTO_RGBA, interpolation="nearest", zorder=3)
_MASCARA_ATUAL = np.zeros((MD, ND), dtype=bool)

FIG.suptitle(
    "Ortorretificação de uma imagem aérea a partir de um MDS — o que o script faz, passo a passo",
    fontsize=14.5, fontweight="bold", y=0.975,
)
_SUBTITULO = FIG.text(0.5, 0.925, "", ha="center", va="top", fontsize=12,
                      fontweight="bold", color=COR_TEXTO)
_RODAPE = FIG.text(0.99, 0.012, "dados: ortorretification_kit  •  script original: ortorretificação.m",
                   ha="right", va="bottom", fontsize=7.5, color="#666666", style="italic")

_EFEMEROS = []


def _ef(artista):
    """Registra um artista que deve sumir no próximo quadro."""
    if isinstance(artista, (list, tuple)):
        for a in artista:
            _EFEMEROS.append(a)
        return artista
    _EFEMEROS.append(artista)
    return artista


def limpar_efemeros():
    for a in _EFEMEROS:
        a.remove()
    _EFEMEROS.clear()


def configurar_painel(ax, titulo, n_col, n_lin, grade=False):
    ax.set_visible(True)
    ax.set_title(titulo, fontsize=9.8, fontweight="bold", color=COR_TEXTO, pad=5)
    ax.set_xlim(-0.5, n_col - 0.5)
    ax.set_ylim(n_lin - 0.5, -0.5)
    ax.tick_params(labelsize=6.5, length=2, pad=1, colors="#555555")
    for lado in ax.spines.values():
        lado.set_color("#888888")
        lado.set_linewidth(0.8)
    if grade:
        ax.set_xticks(np.arange(0, n_col + 1, 100))
        ax.set_yticks(np.arange(0, n_lin + 1, 100))
    ax.set_aspect("equal")


def painel_texto(x, y, texto, *, ha="left", va="top", fontsize=9.0, mono=True,
                 borda=True, cor=COR_TEXTO, alpha_caixa=0.95, cor_borda=None,
                 linespacing=1.45):
    kw = dict(ha=ha, va=va, fontsize=fontsize, color=cor, zorder=40,
              linespacing=linespacing)
    if mono:
        kw["family"] = "monospace"
    if borda:
        kw["bbox"] = dict(boxstyle="round,pad=0.45", facecolor="white",
                          edgecolor=cor_borda or COR_PAINEL_BORDA,
                          linewidth=1.0, alpha=alpha_caixa)
    return _ef(FIG.text(x, y, texto, **kw))


def _fig_xy(ax, x, y):
    return FIG.transFigure.inverted().transform(ax.transData.transform((x, y)))


def seta_fig(p_a, p_b, cor=COR_CELULA, texto=None, rad=-0.22, lw=1.8,
             fontsize=8.5, dy_texto=0.035):
    """Seta em coordenadas de figura, com rótulo opcional no meio do arco."""
    seta = FancyArrowPatch(p_a, p_b, transform=FIG.transFigure,
                           connectionstyle=f"arc3,rad={rad}",
                           arrowstyle="-|>", mutation_scale=14,
                           linewidth=lw, color=cor, zorder=35, alpha=0.9)
    _ef(FIG.add_artist(seta))
    if texto:
        mx, my = (p_a[0] + p_b[0]) / 2, (p_a[1] + p_b[1]) / 2
        _ef(FIG.text(mx, my + dy_texto, texto, ha="center", va="bottom",
                     fontsize=fontsize, color=cor, fontweight="bold", zorder=36,
                     bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                               edgecolor=cor, linewidth=0.8, alpha=0.92)))
    return seta


def seta_entre(ax_a, xy_a, ax_b, xy_b, **kw):
    """Seta ligando um ponto de um painel a um ponto de outro."""
    return seta_fig(_fig_xy(ax_a, *xy_a), _fig_xy(ax_b, *xy_b), **kw)


def marcar_celula(ax, col, lin, cor=COR_CELULA, raio=14, lw=1.8, rotulo=None):
    _ef(ax.plot([col], [lin], marker="o", markersize=4.5, color=cor,
                markeredgecolor="white", markeredgewidth=0.7, zorder=20))
    _ef(ax.add_patch(plt.Circle((col, lin), raio, fill=False, edgecolor=cor,
                                linewidth=lw, zorder=20)))
    if rotulo:
        _ef(ax.text(col, lin - raio - 6, rotulo, ha="center", va="bottom",
                    fontsize=8, fontweight="bold", color=cor, zorder=21,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor=cor, linewidth=0.7, alpha=0.9)))


def revelar_orto(mascara):
    """Atualiza a ortoimagem exibida conforme a máscara de células já calculadas."""
    global _MASCARA_ATUAL
    if np.array_equal(mascara, _MASCARA_ATUAL):
        return
    ORTO_RGBA[..., 3] = np.where(mascara, 255, 0).astype(np.uint8)
    IM_ORTO.set_data(ORTO_RGBA)
    _MASCARA_ATUAL = mascara.copy()


def esconder_zooms():
    for ax in (AX_Z1, AX_Z2, AX_Z3):
        ax.set_visible(False)


def preparar_zoom(ax, pos, titulo, cor_titulo=COR_TEXTO):
    ax.set_visible(True)
    ax.set_position(pos)
    ax.clear()
    ax.set_title(titulo, fontsize=8.2, fontweight="bold", color=cor_titulo, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ax.spines.values():
        lado.set_color(cor_titulo)
        lado.set_linewidth(1.2)
    return ax


# ---------------------------------------------------------------------------
# Blocos de desenho reutilizados por várias etapas
# ---------------------------------------------------------------------------
def desenhar_pontos_apoio(n=None, tamanho=16):
    n = len(TERRENO) if n is None else n
    if n <= 0:
        return
    _ef(AX_IMG.scatter(IMAGEM[:n, 0], IMAGEM[:n, 1], s=tamanho, marker="+",
                       color=COR_APOIO, linewidths=1.1, zorder=18))
    _ef(AX_MDS.scatter(APOIO_COL[:n], APOIO_LIN[:n], s=tamanho, marker="+",
                       color=COR_APOIO_ESC, linewidths=1.1, zorder=18))


def desenhar_footprint(alpha=1.0):
    _ef(AX_IMG.plot(FOOT_C, FOOT_L, color=COR_FOOTPRINT, linewidth=1.6,
                    alpha=alpha, zorder=15))
    _ef(AX_IMG.text(FOOT_C.min() + 6, FOOT_L.min() - 8,
                    "recorte usado pela ortoimagem", fontsize=7.5, color=COR_FOOTPRINT,
                    fontweight="bold", va="bottom", alpha=alpha, zorder=16,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor=COR_FOOTPRINT, linewidth=0.7, alpha=0.85 * alpha)))


def desenhar_grade_vazia(alpha=1.0):
    AX_ORTO.set_facecolor("#ECECEC")
    for v in range(0, ND + 1, 50):
        _ef(AX_ORTO.plot([v - 0.5, v - 0.5], [-0.5, MD - 0.5], color=COR_GRADE,
                         linewidth=0.5, alpha=0.55 * alpha, zorder=1))
        _ef(AX_ORTO.plot([-0.5, ND - 0.5], [v - 0.5, v - 0.5], color=COR_GRADE,
                         linewidth=0.5, alpha=0.55 * alpha, zorder=1))


def texto_tfw():
    return ("MDS.tfw  (arquivo de mundo)\n"
            f"  resolução ...... {_br(RESOL, 1)} m / célula\n"
            f"  E0 (canto) ..... {_br(E0, 2)} m\n"
            f"  N0 (canto) ..... {_br(N0, 2)} m\n"
            "\n"
            "  E = E0 + (j · resol) − resol\n"
            "  N = N0 − (i · resol) + resol")


def texto_matriz_X(linhas=2):
    cab = "X = A · Bᵀ · (B · Bᵀ)⁻¹        (4 × 4)\n\n"
    corpo = []
    nomes = ["c", "l"]
    for k in range(min(linhas, 2)):
        corpo.append(f"  {nomes[k]} = {_br_sinal(X[k, 0], 6)}·E "
                     f"{_br_sinal(X[k, 1], 6)}·N "
                     f"{_br_sinal(X[k, 2], 6)}·Z "
                     f"{_br_sinal(X[k, 3], 2)}")
    return cab + "\n".join(corpo)


# ---------------------------------------------------------------------------
# Etapa 8: uma célula, passo a passo
# ---------------------------------------------------------------------------
def _dados_celula(i0, j0):
    E = E0 + j0 * RESOL
    N = N0 - i0 * RESOL
    Z = Z_MDS[i0, j0]
    c, l = projetar(E, N, Z)
    return E, N, Z, c, l


def desenhar_celula_passo(i0, j0, descricao, fase):
    """fase: 0 célula da orto → 1 Z do MDS → 2 projeção → 3 bilinear → 4 grava."""
    E, N, Z, c, l = _dados_celula(i0, j0)
    ci, li = int(np.floor(c)), int(np.floor(l))
    dc, dl = c - ci, l - li
    c_fixo, l_fixo = projetar(E, N, Z_PLANO)
    desloc = math.hypot(c - c_fixo, l - l_fixo)

    # --- a célula, no MDS e na grade de saída ---
    marcar_celula(AX_MDS, j0, i0, cor=COR_CELULA, raio=16,
                  rotulo=f"i={i0 + 1}, j={j0 + 1}")
    marcar_celula(AX_ORTO, j0, i0, cor=COR_CELULA, raio=16)

    linhas = [f"célula i = {i0 + 1}, j = {j0 + 1}   ({descricao})",
              f"E = E0 + (j·resol) − resol = {_br(E, 2)} m",
              f"N = N0 − (i·resol) + resol = {_br(N, 2)} m"]
    if fase >= 1:
        linhas.append(f"Z = MDS(i,j) + 700         = {_br(Z, 2)} m")
    if fase >= 2:
        linhas += ["[c, l]ᵀ = X · [E, N, Z, 1]ᵀ",
                   f"  c = {_br(c, 3)} → c = {ci}, dc = {_br(dc, 3)}",
                   f"  l = {_br(l, 3)} → l = {li}, dl = {_br(dl, 3)}",
                   f"  com Z fixo: {_br(desloc, 1)} px adiante"]
    if fase >= 3:
        linhas += ["aux1 = dc·I(l,c+1)  + (1−dc)·I(l,c)",
                   "aux2 = dc·I(l+1,c+1)+ (1−dc)·I(l+1,c)",
                   "aux3 = round( dl·aux2 + (1−dl)·aux1 )"]
    if fase >= 4:
        cor = ORTO[i0, j0]
        linhas.append(f"Orto({i0 + 1},{j0 + 1}) ← ({cor[0]}, {cor[1]}, {cor[2]})  ✓")
    painel_texto(0.028, 0.320, "\n".join(linhas), fontsize=8.1, linespacing=1.5)

    # --- zoom do MDS ---
    meia = 26
    ri, rf = max(0, i0 - meia), min(MD, i0 + meia)
    cj, cf = max(0, j0 - meia), min(ND, j0 + meia)
    ax = preparar_zoom(AX_Z1, [0.292, 0.045, 0.1322, 0.235],
                       "MDS (zoom): o Z da célula", COR_CELULA)
    ax.imshow(Z_MDS[ri:rf, cj:cf], cmap="terrain", interpolation="nearest",
              vmin=Z_MDS.min(), vmax=Z_MDS.max())
    ax.plot([j0 - cj], [i0 - ri], marker="s", markersize=11, markerfacecolor="none",
            markeredgecolor="white", markeredgewidth=3.0)
    ax.plot([j0 - cj], [i0 - ri], marker="s", markersize=11, markerfacecolor="none",
            markeredgecolor=COR_CELULA, markeredgewidth=1.8)
    if fase >= 1:
        ax.text(0.5, 0.03, f"Z = {_br(Z, 0)} m", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=9, fontweight="bold",
                color=COR_TEXTO,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor=COR_CELULA, linewidth=1.0, alpha=0.93))

    if fase < 2:
        AX_Z2.set_visible(False)
        AX_Z3.set_visible(False)
        return

    # --- posição amostrada na imagem original ---
    marcar_celula(AX_IMG, c, l, cor=COR_AMOSTRA, raio=18)
    seta_entre(AX_MDS, (j0, i0), AX_IMG, (c, l), cor=COR_AMOSTRA,
               texto="X · [E, N, Z, 1]ᵀ", rad=0.22, lw=1.6, dy_texto=0.012)

    # o mesmo ponto, se ignorássemos o MDS
    _ef(AX_IMG.plot([c_fixo], [l_fixo], marker="x", markersize=8, color=COR_SEM_MDS,
                    markeredgewidth=2.0, zorder=19))
    _ef(AX_IMG.plot([c_fixo, c], [l_fixo, l], color=COR_SEM_MDS, linewidth=1.2,
                    linestyle=":", zorder=18))
    if desloc >= 5:
        _ef(AX_IMG.text(c_fixo + 14, l_fixo - 10,
                        f"Z fixo: {_br(desloc, 1)} px fora",
                        ha="left", va="bottom", fontsize=7.4, color=COR_SEM_MDS,
                        fontweight="bold", zorder=19,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                  edgecolor=COR_SEM_MDS, linewidth=0.7, alpha=0.9)))

    # --- zoom da imagem: os 4 pixels da bilinear ---
    meia_p = 5
    ax = preparar_zoom(AX_Z2, [0.452, 0.045, 0.1322, 0.235],
                       "imagem (zoom): os 4 vizinhos", COR_AMOSTRA)
    l1, l2 = li - meia_p, li + meia_p + 2
    c1, c2 = ci - meia_p, ci + meia_p + 2
    ax.imshow(IMG_SRC[l1:l2, c1:c2], interpolation="nearest",
              extent=[c1 - 0.5, c2 - 0.5, l2 - 0.5, l1 - 0.5])
    ax.set_xlim(c1 - 0.5, c2 - 0.5)
    ax.set_ylim(l2 - 0.5, l1 - 0.5)
    if fase >= 3:
        ax.add_patch(Rectangle((ci - 0.5, li - 0.5), 2, 2, fill=False,
                               edgecolor=COR_DESTAQUE, linewidth=2.2, zorder=6))
        for (pc, pl) in [(ci, li), (ci + 1, li), (ci, li + 1), (ci + 1, li + 1)]:
            ax.plot([pc], [pl], marker="s", markersize=4, color=COR_DESTAQUE,
                    markeredgecolor="black", markeredgewidth=0.5, zorder=7)
    ax.plot([c], [l], marker="o", markersize=7, markerfacecolor=COR_AMOSTRA,
            markeredgecolor="white", markeredgewidth=1.2, zorder=8)
    ax.text(0.5, 0.03, f"dc = {_br(dc, 2)}   dl = {_br(dl, 2)}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8.2,
            fontweight="bold", color=COR_TEXTO,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor=COR_AMOSTRA, linewidth=1.0, alpha=0.93))

    if fase < 3:
        AX_Z3.set_visible(False)
        return

    # --- o valor interpolado: com o Z do MDS × com Z fixo ---
    cor_ok = ORTO[i0, j0]
    cor_fixo = ORTO_PLANA[i0, j0]
    pos_z3 = [0.700, 0.045, 0.200, 0.235]
    ax = preparar_zoom(AX_Z3, pos_z3, "aux3 — o valor amostrado", COR_CELULA)
    faixas = np.stack([cor_ok, cor_fixo]).reshape(1, 2, 3)
    ax.imshow(faixas, interpolation="nearest", extent=[0, 2, 0, 1], aspect="auto")
    for k, (rotulo, cor, cor_borda) in enumerate(
            [("Z do MDS  ✓", cor_ok, COR_CELULA), ("Z fixo  ✗", cor_fixo, COR_SEM_MDS)]):
        ax.text(0.5 + k, 0.88, rotulo, ha="center", va="center", fontsize=8,
                fontweight="bold", color=COR_TEXTO,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                          edgecolor=cor_borda, linewidth=1.0, alpha=0.93))
        ax.text(0.5 + k, 0.42, f"R {cor[0]}\nG {cor[1]}\nB {cor[2]}", ha="center",
                va="center", fontsize=8.5, family="monospace", color=COR_TEXTO,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor="#BBBBBB", linewidth=0.8, alpha=0.9))

    if fase >= 4:
        seta_fig((pos_z3[0] + pos_z3[2] * 0.25, pos_z3[1] + pos_z3[3] + 0.035),
                 _fig_xy(AX_ORTO, j0, i0), cor=COR_CELULA, rad=-0.18, lw=1.6,
                 texto="Orto(i, j)", fontsize=8.2, dy_texto=0.01)


# ---------------------------------------------------------------------------
# Composição de cada quadro
# ---------------------------------------------------------------------------
def desenhar_frame(t):
    limpar_efemeros()
    esconder_zooms()
    _SUBTITULO.set_text(etapa_titulo(t))

    AX_IMG.set_visible(t >= 0)
    AX_MDS.set_visible(t >= T_MDS_INI)
    AX_CBAR.set_visible(t >= T_MDS_INI)
    AX_ORTO.set_visible(t >= T_GRADE_INI)

    configurar_painel(AX_IMG, "imagem.tif — 650 × 650 px (original)", NR, MR, grade=True)
    IM_SRC.set_alpha(_ease(t / DUR_IMG) if t < T_IMG_FIM else 1.0)

    if t >= T_MDS_INI:
        configurar_painel(AX_MDS, "MDS.tif — 500 × 500 células de 0,7 m", ND, MD, grade=True)
        IM_MDS.set_alpha(_ease((t - T_MDS_INI) / DUR_MDS) if t < T_MDS_FIM else 1.0)

    if t >= T_GRADE_INI:
        configurar_painel(AX_ORTO, "ortoimagem — 500 × 500, grade E, N", ND, MD, grade=True)
        desenhar_grade_vazia()

    # ----- 1. imagem original -----
    if t < T_IMG_FIM:
        revelar_orto(np.zeros((MD, ND), bool))
        painel_texto(
            0.40, 0.80,
            "imagem.tif — imagem aérea colorida, 650 × 650 px\n\n"
            "Geometria de PROJEÇÃO CENTRAL: cada pixel é a interseção de um\n"
            "raio que passa pelo centro de projeção da câmera. Objetos altos\n"
            "aparecem DESLOCADOS radialmente (os prédios \"caem\" para fora).\n\n"
            "Não dá para medir distâncias nem sobrepor a um mapa — é isso que\n"
            "a ortorretificação vai corrigir.",
            fontsize=9.5, mono=False)
        return

    # ----- 2. o MDS e o .tfw -----
    if t < T_MDS_FIM:
        painel_texto(0.055, 0.30, texto_tfw(), fontsize=9.0)
        painel_texto(0.46, 0.30,
                     "MDS.tif — Modelo Digital de SUPERFÍCIE\n\n"
                     "500 × 500 células de 0,7 m, valores de 204 a 238; o script\n"
                     "soma 700 m, chegando a altitudes de 904 a 938 m.\n\n"
                     "Inclui edifícios e árvores (não só o solo). É o Z de cada\n"
                     "célula que vai corrigir o deslocamento devido ao relevo.",
                     fontsize=9.5, mono=False)
        return

    # ----- 3. a grade de saída, vazia -----
    if t < T_GRADE_FIM:
        painel_texto(0.055, 0.30,
                     "A ortoimagem usa a MESMA grade do MDS — e o mesmo arquivo de mundo\n"
                     "(orto-Colorida.tfw é igual a MDS.tfw). Cada célula (i, j) já sabe o seu\n"
                     "(E, N) e o seu Z; falta descobrir a COR. É o que o laço vai fazer:\n"
                     "percorrer a grade de SAÍDA e buscar, para cada célula, o valor\n"
                     "correspondente na imagem original — o método indireto.",
                     fontsize=9.5, mono=False)
        return

    # ----- 4. pontos de apoio -----
    if t < T_PONTOS_FIM:
        frac = _clamp01((t - T_PONTOS_INI) / (DUR_PONTOS * 0.8))
        n = max(2, int(frac * len(TERRENO)))
        n -= n % 2
        desenhar_pontos_apoio(n=n, tamanho=34)
        if n >= 2:
            k = n - 1
            seta_entre(AX_MDS, (APOIO_COL[k], APOIO_LIN[k]),
                       AX_IMG, (IMAGEM[k, 0], IMAGEM[k, 1]),
                       cor=COR_APOIO, rad=0.3, lw=1.4)
        painel_texto(
            0.055, 0.30,
            "Terreno (B)                          Imagem (A)\n"
            "  E            N           Z           c     l\n"
            + "\n".join(
                f"  {TERRENO[k, 0]:.2f}  {TERRENO[k, 1]:.2f}  {TERRENO[k, 2]:.0f}"
                f"     {IMAGEM[k, 0]:.0f}   {IMAGEM[k, 1]:.0f}"
                for k in range(max(0, n - 4), n)
            ),
            fontsize=8.4)
        painel_texto(
            0.46, 0.30,
            f"{n} de {len(TERRENO)} pontos de apoio medidos\n\n"
            "Cada ponto foi identificado nos dois espaços: no terreno (E, N, Z,\n"
            "em UTM) e na imagem (coluna c, linha l, em pixels).\n\n"
            "Eles vêm AOS PARES — base e topo do mesmo edifício, com o mesmo\n"
            "(E, N) e Z diferentes. Assim o ajuste também fica amarrado em Z.",
            fontsize=9.5, mono=False)
        return

    desenhar_pontos_apoio(tamanho=34)

    # ----- 5. ajuste -----
    if t < T_AJUSTE_FIM:
        frac = _clamp01((t - T_AJUSTE_INI) / (DUR_AJUSTE * 0.55))
        painel_texto(0.055, 0.30,
                     "B = Terreno'   (4 × 30)     A = Imagem'   (4 × 30)\n"
                     "\n"
                     "        A  =  X · B          →  mais equações que incógnitas\n"
                     "\n"
                     + texto_matriz_X(linhas=1 if frac < 0.5 else 2),
                     fontsize=8.8)
        if frac > 0.75:
            painel_texto(
                0.055, 0.095,
                "O termo em Z é o coração da ortorretificação: mudar 1 m em Z desloca a amostragem em "
                f"{math.hypot(X[0, 2], X[1, 2]):.2f} px na imagem.",
                fontsize=9.2, mono=False, cor_borda=COR_DESTAQUE)
        if frac > 0.55:
            desenhar_footprint(alpha=_clamp01((frac - 0.55) / 0.3))
        return

    desenhar_footprint()

    # ----- 6. resíduos -----
    if t < T_RES_FIM:
        escala = 60
        _ef(AX_IMG.quiver(IMAGEM[:, 0], IMAGEM[:, 1],
                          RESIDUO[0] * escala, RESIDUO[1] * escala,
                          color=COR_RESIDUO, angles="xy", scale_units="xy",
                          scale=1, width=0.006, zorder=19))
        painel_texto(
            0.055, 0.30,
            "Resíduo = X · B − A        (em pixels da imagem)\n"
            "\n"
            f"  máximo |Δc| ................ {_br(np.abs(RESIDUO[0]).max(), 2)} px\n"
            f"  máximo |Δl| ................ {_br(np.abs(RESIDUO[1]).max(), 2)} px\n"
            f"  maior resíduo (vetorial) ... {_br(MAIOR_RESIDUO, 2)} px\n"
            f"  erro médio quadrático ...... {_br(EMQ_APOIO, 2)} px\n"
            f"  ... no terreno ............. {_br(EMQ_APOIO * RESOL, 2)} m",
            fontsize=9.0)
        painel_texto(
            0.46, 0.30,
            "Os vetores sobre a imagem estão ampliados 60 ×. Na prática o pior\n"
            f"ponto erra {_br(MAIOR_RESIDUO, 2)} px e o conjunto fica em {_br(EMQ_APOIO, 2)} px "
            f"≈ {_br(EMQ_APOIO * RESOL, 2)} m no terreno.\n\n"
            "Resíduo pequeno e sem padrão sistemático = o modelo linear 3D → 2D\n"
            "descreve bem a geometria desta imagem.",
            fontsize=9.5, mono=False)
        return

    # ----- 7. verificação -----
    if t < T_VERIF_FIM:
        frac = _clamp01((t - T_VERIF_INI) / (DUR_VERIF * 0.5))
        n = max(1, int(math.ceil(frac * len(TERR_VERIF))))
        _ef(AX_IMG.scatter(IMAG_VERIF[:n, 0], IMAG_VERIF[:n, 1], s=70, marker="o",
                           facecolors="none", edgecolors=COR_VERIF, linewidths=1.8,
                           zorder=19))
        _ef(AX_MDS.scatter(VERIF_COL[:n], VERIF_LIN[:n], s=70, marker="o",
                           facecolors="none", edgecolors=COR_VERIF, linewidths=1.8,
                           zorder=19))
        linhas = ["Residuo2 = X · Terr_Verif − Imag_Verif", "",
                  "  ponto     Δc (px)   Δl (px)"]
        for k in range(n):
            linhas.append(f"    V{k + 1}      {_br_sinal(RESIDUO2[0, k], 2, 6)}"
                          f"    {_br_sinal(RESIDUO2[1, k], 2, 6)}")
        linhas += ["", f"  EMQ nos pontos de verificação: {_br(EMQ_VERIF, 2)} px"]
        painel_texto(0.055, 0.30, "\n".join(linhas), fontsize=9.0,
                     cor_borda=COR_VERIF)
        painel_texto(
            0.46, 0.30,
            "Estes 5 pontos NÃO entraram no ajuste. Servem para checar se X\n"
            "funciona fora dos pontos usados para calculá-lo — é a diferença\n"
            "entre \"o ajuste fechou\" e \"o modelo é confiável\".\n\n"
            f"Resíduo de {_br(EMQ_VERIF, 2)} px ≈ {_br(EMQ_VERIF * RESOL, 2)} m no terreno: pode ortorretificar.",
            fontsize=9.5, mono=False)
        return

    # ----- 8. célula a célula -----
    if t < T_CEL_FIM:
        dur_cada = DUR_CELULAS / len(CELULAS_EXEMPLO)
        k = min(len(CELULAS_EXEMPLO) - 1, int((t - T_CEL_INI) / dur_cada))
        frac = _clamp01(((t - T_CEL_INI) - k * dur_cada) / dur_cada)
        # o primeiro exemplo é mais lento (5 fases); os outros repetem rápido
        fase = min(4, int(frac * 5.4)) if k == 0 else min(4, int(frac * 6.5))

        mascara = np.zeros((MD, ND), bool)
        for kk in range(k):
            i_ant, j_ant, _ = CELULAS_EXEMPLO[kk]
            mascara[i_ant, j_ant] = True
            marcar_celula(AX_ORTO, j_ant, i_ant, cor=COR_CELULA, raio=10, lw=1.0)
        if fase >= 4:
            i0, j0, _ = CELULAS_EXEMPLO[k]
            mascara[i0, j0] = True
        revelar_orto(mascara)

        desenhar_celula_passo(*CELULAS_EXEMPLO[k], fase)
        return

    # ----- 9. varredura completa -----
    if t < T_VAR_FIM:
        frac = _ease(_clamp01((t - T_VAR_INI) / (DUR_VARRED * 0.92)))
        linha_atual = int(frac * MD)
        mascara = np.zeros((MD, ND), bool)
        mascara[:linha_atual] = True
        revelar_orto(mascara)

        if 0 < linha_atual < MD:
            _ef(AX_ORTO.plot([-0.5, ND - 0.5], [linha_atual, linha_atual],
                             color=COR_CELULA, linewidth=1.6, zorder=20))
            _ef(AX_MDS.plot([-0.5, ND - 0.5], [linha_atual, linha_atual],
                            color=COR_CELULA, linewidth=1.6, zorder=20))
            _ef(AX_IMG.plot(COL_ORTO[linha_atual], LIN_ORTO[linha_atual],
                            color=COR_AMOSTRA, linewidth=1.8, zorder=20))
            seta_entre(AX_MDS, (ND / 2, linha_atual), AX_IMG,
                       (COL_ORTO[linha_atual, ND // 2], LIN_ORTO[linha_atual, ND // 2]),
                       cor=COR_AMOSTRA, rad=0.28, lw=1.4)

        feitas = linha_atual * ND
        painel_texto(
            0.055, 0.30,
            "for i = 1 : 500          % linhas da grade de saída\n"
            "  for j = 1 : 500        % colunas\n"
            "      E = E0 + (j*resol) - resol;\n"
            "      N = N0 - (i*resol) + resol;\n"
            "      Bt = [E; N; MDS(i,j)+700; 1];\n"
            "      Ai = X * Bt;              % onde cair na imagem\n"
            "      Orto(i,j,1:3) = bilinear(Ai);\n"
            "  end\n"
            "end",
            fontsize=8.8)
        painel_texto(
            0.46, 0.30,
            f"células calculadas: {_br(feitas, 0)} de {_br(MD * ND, 0)}\n\n"
            "Repare na linha vermelha sobre a imagem original: enquanto a saída\n"
            "é varrida em linhas retas, a amostragem na imagem percorre um\n"
            "caminho torto — porque cada célula entra com o SEU próprio Z.\n\n"
            "É essa deformação, célula a célula, que \"desentorta\" a imagem.",
            fontsize=9.5, mono=False, cor_borda=COR_AMOSTRA)
        return

    revelar_orto(np.ones((MD, ND), bool))

    # ----- 10. com MDS × Z constante -----
    if t < T_CMP_FIM:
        i0, j0, _ = CELULAS_EXEMPLO[0]
        E, N, Z, c, l = _dados_celula(i0, j0)
        c_p, l_p = projetar(E, N, Z_PLANO)
        desloc = math.hypot(c - c_p, l - l_p)

        z1, z2 = ZOOM_LIN, ZOOM_LIN + ZOOM_TAM
        j1, j2 = ZOOM_COL, ZOOM_COL + ZOOM_TAM
        for ax in (AX_ORTO, AX_MDS):
            _ef(ax.add_patch(Rectangle((j1, z1), ZOOM_TAM, ZOOM_TAM, fill=False,
                                       edgecolor=COR_DESTAQUE, linewidth=2.0, zorder=22)))

        ax = preparar_zoom(AX_Z1, [0.268, 0.035, 0.152, 0.245],
                           "sem MDS  (Z constante)", COR_SEM_MDS)
        ax.imshow(ORTO_PLANA[z1:z2, j1:j2], interpolation="nearest")
        ax = preparar_zoom(AX_Z2, [0.432, 0.035, 0.152, 0.245],
                           "com MDS  (o que o script faz)", COR_CELULA)
        ax.imshow(ORTO[z1:z2, j1:j2], interpolation="nearest")
        AX_Z3.set_visible(False)

        painel_texto(
            0.028, 0.285,
            "Mesmo laço, uma única diferença:\no Z que entra em [E, N, Z, 1]ᵀ.\n\n"
            f"No telhado do exemplo, usar\nZ = {_br(Z, 0)} m em vez de {_br(Z_PLANO, 0)} m\n"
            f"desloca a amostragem em\n{_br(desloc, 1)} px ≈ {_br(desloc * RESOL, 1)} m no terreno.",
            fontsize=9.2, mono=False, cor_borda=COR_DESTAQUE)
        painel_texto(
            0.605, 0.285,
            "À esquerda, com Z constante, o edifício alto fica fora de lugar:\n"
            "sobra o deslocamento devido ao relevo, exatamente como na imagem\n"
            "original. O chão, que está perto de Z = 908 m, quase não muda.\n\n"
            "À direita, cada célula usou o seu próprio Z: os telhados voltam\n"
            "para a posição planimétrica correta. Como o MDS é de SUPERFÍCIE,\n"
            "o resultado é uma orto verdadeira — e por isso aparecem oclusões\n"
            "(arraste) onde a imagem não enxergava o chão atrás dos prédios.",
            fontsize=9.4, mono=False)
        return

    # ----- 11. resumo -----
    painel_texto(
        0.055, 0.305,
        "O que o script faz, em cinco linhas\n"
        "\n"
        "  1.  B = Terreno' ; A = Imagem'\n"
        "  2.  X = A·Bᵀ·(B·Bᵀ)⁻¹            mínimos quadrados, 30 pontos\n"
        "  3.  E, N  ←  arquivo de mundo (.tfw)\n"
        "  4.  Z  ←  MDS(i,j) + 700          um Z para CADA célula\n"
        "  5.  Orto(i,j) ← bilinear( X·[E,N,Z,1]ᵀ )",
        fontsize=9.0)
    painel_texto(
        0.53, 0.305,
        "Saída: orto-Colorida.tif + o mesmo .tfw do MDS.\n\n"
        "É retificação DIFERENCIAL: não existe uma transformação única para a\n"
        "imagem inteira — cada célula é corrigida com a sua própria altitude.\n\n"
        "Limites deste script, que valem dizer em aula: X é uma transformação\n"
        "linear 3D → 2D ajustada por pontos, uma aproximação da colinearidade\n"
        "(não há orientação exterior nem distorção de lente explícitas); a\n"
        "reamostragem é bilinear; e não há tratamento de células que caiam\n"
        "fora da imagem.",
        fontsize=9.2, mono=False)


# ---------------------------------------------------------------------------
# Montagem da animação
# ---------------------------------------------------------------------------
def criar_animacao():
    def update(frame):
        desenhar_frame(frame / FPS)
        return []

    return animation.FuncAnimation(FIG, update, frames=TOTAL_FRAMES,
                                   interval=1000 / FPS)


def exportar_gif_via_ffmpeg(mp4_path, gif_path, fps=10, largura=1200):
    """Converte o .mp4 em .gif via paleta otimizada do ffmpeg.

    Evita o PillowWriter do matplotlib (que nesta máquina distorce os quadros)
    e, com `stats_mode=diff` + `diff_mode=rectangle`, mantém o arquivo pequeno
    mesmo com conteúdo fotográfico, já que boa parte da tela fica parada.
    """
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        paleta = f"{tmp}/paleta.png"
        filtro_paleta = (f"fps={fps},scale={largura}:-1:flags=lanczos,"
                         "palettegen=stats_mode=diff")
        filtro_uso = (f"fps={fps},scale={largura}:-1:flags=lanczos[x];"
                      "[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")

        subprocess.run(["ffmpeg", "-y", "-i", mp4_path, "-vf", filtro_paleta, paleta],
                       check=True, capture_output=True)
        subprocess.run(["ffmpeg", "-y", "-i", mp4_path, "-i", paleta,
                        "-filter_complex", filtro_uso, gif_path],
                       check=True, capture_output=True)


if __name__ == "__main__":
    print(f"Transformação ajustada (EMQ apoio {EMQ_APOIO:.2f} px, "
          f"verificação {EMQ_VERIF:.2f} px)")
    print(f"Renderizando {TOTAL_FRAMES} quadros ({T_TOTAL:.1f}s a {FPS}fps)...")

    anim = criar_animacao()
    writer = animation.FFMpegWriter(fps=FPS, bitrate=3600)
    anim.save(str(AQUI / f"{OUTPUT_BASENAME}.mp4"), writer=writer, dpi=125)
    plt.close(FIG)
    print(f"Animação salva em {OUTPUT_BASENAME}.mp4")

    exportar_gif_via_ffmpeg(str(AQUI / f"{OUTPUT_BASENAME}.mp4"),
                            str(AQUI / f"{OUTPUT_BASENAME}.gif"))
    print(f"Animação salva em {OUTPUT_BASENAME}.gif")
