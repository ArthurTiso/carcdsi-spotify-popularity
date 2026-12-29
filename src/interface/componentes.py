"""Componentes visuais do app: cabeçalho, painel com a régua 0–100 e gráfico SHAP.

Só cuidam da aparência; os números chegam prontos de src/modelo e src/analise.
Todo texto vindo dos dados passa por html.escape antes de entrar no HTML.
"""
from html import escape
from pathlib import Path

import streamlit as st


# Cores do gráfico SHAP: o azul e o vermelho das figuras (src/graficos.py),
# em tons mais claros para o fundo escuro do app.
AZUL, VERMELHO, GRADE, TEXTO_2 = "#338ced", "#eb6263", "#2c3833", "#a3b3aa"

ESTILO = Path(__file__).with_name("estilo.css")

# Nomes dos atributos como aparecem na tela
NOMES = {
    "track_genre": "Gênero", "danceability": "Dançabilidade", "energy": "Energia",
    "loudness": "Volume médio", "speechiness": "Presença de fala",
    "acousticness": "Acústica", "instrumentalness": "Instrumental",
    "liveness": "Ao vivo", "valence": "Positividade", "tempo": "Andamento",
    "duracao_min": "Duração", "explicit": "Conteúdo explícito", "mode": "Modo",
    "key": "Tonalidade", "time_signature": "Compasso",
}


def br(valor, casas=1, sinal=False):
    """Número com vírgula decimal: 67.04 -> '67,0'."""
    valor = round(valor, casas) or 0.0  # "or 0.0" evita "-0,0"
    return f"{valor:{'+' if sinal else ''}.{casas}f}".replace(".", ",")


def aplicar_estilo():
    st.html(f"<style>{ESTILO.read_text(encoding='utf-8')}</style>")


def cabecalho(titulo, subtitulo, fatos):
    """Título à esquerda e fatos (rótulo, valor) à direita."""
    itens = "".join(f"<div><span>{escape(r)}</span><b>{escape(v)}</b></div>" for r, v in fatos)
    st.html(f'<div class="topo"><div class="titulo"><h1>{escape(titulo)}</h1><p>{escape(subtitulo)}</p></div>'
            f'<div class="fatos">{itens}</div></div>')


def secao(titulo, texto="", primeira=False):
    """Título de seção; primeira=True tira o respiro de cima (início da aba)."""
    paragrafo = f"<p>{escape(texto)}</p>" if texto else ""
    st.html(f'<div class="secao{" primeira" if primeira else ""}"><h2>{escape(titulo)}</h2>{paragrafo}</div>')


def grupo(titulo):
    st.html(f'<p class="grupo">{escape(titulo)}</p>')


def vazio(titulo, texto):
    st.html(f'<div class="vazio"><b>{escape(titulo)}</b>{escape(texto)}</div>')


def painel(titulo, subtitulo, marcas, faixa=None, compacto=False):
    """Números em destaque e a posição de cada um na escala de 0 a 100.

    marcas: lista de (tipo, rótulo, valor, casas, nota), tipo em real/prevista/genero.
    faixa: (início, fim) do intervalo da previsão, sombreado na régua.
    """
    numeros, pontos, falado = "", "", []
    for tipo, rotulo, valor, casas, nota in marcas:
        texto = br(valor, casas)
        numeros += (f'<div><div class="rotulo"><span class="marca {tipo}"></span>'
                    f'{escape(rotulo)}</div><div class="valor">{texto}</div>'
                    f'<div class="nota">{escape(nota)}</div></div>')
        pontos += (f'<span class="marca {tipo}" style="left:{valor:.2f}%" '
                   f'title="{escape(rotulo)}: {texto}"></span>')
        falado.append(f"{rotulo}: {texto}")
    sombra = legenda = ""
    if faixa:
        inicio, fim = faixa
        sombra = f'<span class="faixa" style="left:{inicio}%;width:{fim - inicio}%"></span>'
        legenda = (f'<p class="legenda">Faixa clara: previsão ± erro médio do modelo '
                   f"({br(inicio, 0)} a {br(fim, 0)}).</p>")
    escala = "".join(f'<span style="left:{v}%">{v}</span>' for v in range(0, 101, 25))
    st.html(f'<div class="painel{" compacto" if compacto else ""}"><h2>{escape(titulo)}</h2>'
            f'<p class="sub">{escape(subtitulo)}</p><div class="numeros">{numeros}</div>'
            f'<div class="regua" role="img" aria-label="{escape("; ".join(falado))}">'
            f'<span class="trilho"></span>{sombra}{pontos}</div>'
            f'<div class="escala">{escala}</div>{legenda}</div>')


def lista_mudancas(mudancas):
    """Tabela "de → para" com as mudanças feitas no simulador."""
    def texto(v):
        return br(v, 2) if isinstance(v, float) else str(v)
    linhas = "".join(
        f"<tr><td>{escape(NOMES[m['atributo']])}</td><td><span class='de'>"
        f"{escape(texto(m['de']))} →</span> {escape(texto(m['para']))}</td></tr>"
        for m in mudancas)
    st.html(f'<table class="mudancas">{linhas}</table>')


def grafico_shap(resultado):
    """Barras SHAP em Vega-Lite: desenhadas no navegador (sem arquivo de imagem
    temporário, que às vezes chegava quebrado após atualizar a página)."""
    contrib = list(resultado["explicacao_shap"]["contribuicoes_por_atributo"].items())[:10]
    valores = [{"atributo": NOMES[a], "valor": round(v, 2),
                "efeito": "aumenta" if v >= 0 else "diminui", "rotulo": br(v, 1, sinal=True)}
               for a, v in contrib]
    maior, menor = max(0, *(v for _, v in contrib)), min(0, *(v for _, v in contrib))
    folga = (maior - menor) * 0.18 or 1  # espaço para os rótulos fora das barras
    # Ordem explícita (maior |contribuição| no topo): ordenar por campo em cada
    # camada filtrada embaralhava o eixo e escondia rótulos.
    eixo_y = {"field": "atributo", "type": "nominal", "sort": [NOMES[a] for a, _ in contrib],
              "title": None, "axis": {"ticks": False, "domain": False, "labelColor": TEXTO_2,
                                      "labelLimit": 160, "labelOverlap": False,
                                      "labelPadding": 8, "labelFontSize": 13}}
    eixo_x = {"field": "valor", "type": "quantitative",
              "scale": {"domain": [menor - folga, maior + folga], "nice": False},
              "title": "pontos de popularidade (SHAP)",
              "axis": {"grid": True, "gridColor": GRADE, "labelColor": TEXTO_2, "tickCount": 6,
                       "titleColor": TEXTO_2, "titleFontWeight": "normal", "domain": False,
                       "ticks": False}}

    def rotulos(filtro, alinhamento, dx):
        return {"transform": [{"filter": filtro}],
                "mark": {"type": "text", "align": alinhamento, "dx": dx, "color": TEXTO_2,
                         "fontSize": 13},
                "encoding": {"y": eixo_y, "x": eixo_x, "text": {"field": "rotulo"}}}
    return {
        "data": {"values": valores}, "height": {"step": 30},
        "layer": [
            {"mark": {"type": "bar", "cornerRadiusEnd": 4, "size": 18},
             "encoding": {"y": eixo_y, "x": eixo_x,
                          "color": {"field": "efeito", "legend": None,
                                    "scale": {"domain": ["aumenta", "diminui"],
                                              "range": [AZUL, VERMELHO]}},
                          "tooltip": [{"field": "atributo", "title": "atributo"},
                                      {"field": "rotulo", "title": "pontos (SHAP)"}]}},
            rotulos("datum.valor >= 0", "left", 5),
            rotulos("datum.valor < 0", "right", -5),
            {"mark": {"type": "rule", "color": TEXTO_2}, "data": {"values": [{"x": 0}]},
             "encoding": {"x": {"field": "x", "type": "quantitative"}}},
        ],
        "config": {"view": {"stroke": None}, "font": "Figtree, sans-serif"},
    }


def mostrar_shap(resultado):
    base = resultado["explicacao_shap"]["valor_base"]
    grupo("O que somou e o que tirou pontos")
    st.caption(f"O modelo parte da média, {br(base)}, e cada atributo empurra a previsão "
               "para cima (azul) ou para baixo (vermelho).")
    st.vega_lite_chart(grafico_shap(resultado), width="stretch")
