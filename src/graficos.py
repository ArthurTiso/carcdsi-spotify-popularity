"""Estilo comum das figuras (cores, fontes) e função para salvá-las.

Usado pela EDA, pelo treino, pelas análises e pelo app, para que todas as
figuras do projeto e do artigo tenham a mesma aparência.
"""
import matplotlib
matplotlib.use("Agg")  # gera arquivos sem abrir janelas
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.config import PASTA, PASTA_FIGURAS

# Paleta (azul = série principal; laranja = destaque; vermelho/azul = divergente)
AZUL, LARANJA, VERMELHO = "#2a78d6", "#eb6834", "#e34948"
VERDE_AGUA, CINZA = "#1baf7a", "#8a8984"
CINZA_NEUTRO, TEXTO, TEXTO_2, GRADE = "#f0efec", "#0b0b0b", "#52514e", "#e4e3df"
DIVERGENTE = LinearSegmentedColormap.from_list(
    "azul_vermelho", [VERMELHO, CINZA_NEUTRO, AZUL])

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": TEXTO_2,
    "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "white",
})


def salvar(fig, nome):
    """Grava a figura em resultados/figuras/<nome> e fecha."""
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    caminho = PASTA_FIGURAS / nome
    fig.savefig(caminho)
    plt.close(fig)
    print("FIGURA:", caminho.relative_to(PASTA))
