"""Etapa 7 · Análises para o artigo: fatores e previsibilidade da popularidade.

Usa apenas o dataset (dados/processado/spotify_limpo.csv) e o modelo salvo por
treinar.py. Quatro partes:

  camadas        Quanto explicam o gênero, o som e o artista? Compara, em 5
                 divisões: média do gênero → + som (modelo do sistema) →
                 + histórico do artista → tudo junto. O artista entra SÓ nesta
                 análise; o sistema continua prevendo por gênero e som.
  generos        Perfil dos 114 gêneros: quanto o som e o artista explicam
                 dentro de cada um (tipologia "de artista", "de som", "planos").
  contrafactual  Para músicas do teste: quanto a previsão muda trocando o som
                 pelo de músicas reais do mesmo gênero × trocando o gênero
                 (por um sonoramente vizinho ou por qualquer outro).
  gemeos         "Gêmeos sonoros": músicas que soam quase igual (mesmo gênero)
                 têm popularidades parecidas?

Execução:
  python analisar.py                   # todas as partes (~5 min em 4 núcleos)
  python analisar.py --parte gemeos    # só uma parte
Saída: resultados/analise.json e resultados/figuras/10..14_*.png
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from config import ALVO, ATRIBUTOS, GRUPO, NUMERICAS, PASTA_RESULTADOS, SEMENTE
from explorar import AZUL, LARANJA, TEXTO, TEXTO_2, salvar
from prever import carregar_artefato
from treinar import SEMENTES_DIVISAO, carregar_dados, criar_preparo, divisao_principal

ARQUIVO_ANALISE = PASTA_RESULTADOS / "analise.json"
VERDE_AGUA, CINZA = "#1baf7a", "#8a8984"
# Atributos de som (tudo menos o gênero) e os contínuos usados na distância.
SOM = [c for c in ATRIBUTOS if c != "track_genre"]
SOM_CONTINUO = NUMERICAS
# Encolhimento do efeito do artista: artista com n faixas recebe n/(n+K) do
# seu desvio médio em relação ao gênero (poucas faixas → efeito mais fraco).
K_ARTISTA = 5
GENEROS_BR = ["brazil", "forro", "mpb", "pagode", "samba", "sertanejo"]


def r2(y, previsto, referencia):
    """1 − SSE(previsto)/SSE(referência)."""
    return 1 - np.sum((y - previsto) ** 2) / np.sum((y - referencia) ** 2)


# ------------------------------------------------------------------ camadas
def desvio_artista(treino, alvo_treino, media_genero, destino):
    """Desvio encolhido do artista em relação à média do gênero (só treino)."""
    residuo = alvo_treino - treino["track_genre"].map(media_genero).to_numpy()
    soma = pd.Series(residuo).groupby(treino["artista_principal"].to_numpy()).agg(["sum", "size"])
    efeito = soma["sum"] / (soma["size"] + K_ARTISTA)
    return destino["artista_principal"].map(efeito).fillna(0.0).to_numpy()


def desvio_artista_fora_da_dobra(treino, alvo_treino, media_genero):
    """Mesmo desvio para as linhas do treino, calculado sem a própria dobra
    (GroupKFold por grupo_id), para o modelo não aprender com o próprio alvo."""
    saida = np.zeros(len(treino))
    for fora, dentro in GroupKFold(n_splits=5).split(treino, groups=treino[GRUPO]):
        saida[dentro] = desvio_artista(treino.iloc[fora], alvo_treino[fora],
                                       media_genero, treino.iloc[dentro])
    return saida


def modelo_com_artista(modelo_base):
    """Mesmo HistGradientBoosting do sistema + a coluna desvio_artista."""
    preparo = criar_preparo(False)
    preparo.transformers.append(("artista", "passthrough", ["desvio_artista"]))
    parametros = modelo_base.named_steps["modelo"].get_params()
    return Pipeline([("preparo", preparo),
                     ("modelo", HistGradientBoostingRegressor(**parametros))])


def parte_camadas(dados, artefato):
    print("\n[camadas] média do gênero → + som → + artista → tudo, em "
          f"{len(SEMENTES_DIVISAO)} divisões")
    camadas = ["genero", "genero_som", "genero_artista", "genero_som_artista"]
    rodadas, previsoes = [], []
    for semente in SEMENTES_DIVISAO:
        inicio = time.time()
        itr, ite = divisao_principal(dados, semente)
        treino, teste = dados.iloc[itr].reset_index(drop=True), dados.iloc[ite].reset_index(drop=True)
        yt, ye = treino[ALVO].to_numpy(float), teste[ALVO].to_numpy(float)
        media_genero = treino.groupby("track_genre")[ALVO].mean()
        p = {"genero": teste["track_genre"].map(media_genero).to_numpy()}
        p["genero_som"] = clone(artefato["modelo"]).fit(treino[ATRIBUTOS], yt).predict(teste[ATRIBUTOS])
        dev_teste = desvio_artista(treino, yt, media_genero, teste)
        p["genero_artista"] = p["genero"] + dev_teste
        Xt = treino[ATRIBUTOS].assign(desvio_artista=desvio_artista_fora_da_dobra(treino, yt, media_genero))
        Xe = teste[ATRIBUTOS].assign(desvio_artista=dev_teste)
        p["genero_som_artista"] = modelo_com_artista(artefato["modelo"]).fit(Xt, yt).predict(Xe)
        p = {k: np.clip(v, 0, 100) for k, v in p.items()}
        conhecido = teste["artista_principal"].isin(set(treino["artista_principal"])).to_numpy()
        media_global = yt.mean()
        linha = {"semente": semente, "artista_conhecido_no_teste": float(conhecido.mean())}
        for c in camadas:
            linha[f"R2_{c}"] = r2(ye, p[c], media_global)
            linha[f"MAE_{c}"] = float(np.mean(np.abs(ye - p[c])))
            linha[f"R2_intra_genero_{c}"] = r2(ye, p[c], p["genero"])
            linha[f"R2_{c}_artista_conhecido"] = r2(ye[conhecido], p[c][conhecido], media_global)
            linha[f"R2_{c}_artista_novo"] = r2(ye[~conhecido], p[c][~conhecido], media_global)
        rodadas.append(linha)
        previsoes.append(pd.DataFrame({"track_genre": teste["track_genre"], "y": ye,
                                       **{c: p[c] for c in camadas}}))
        print(f"  semente {semente:>2}: " + " | ".join(
            f"{c} R² {linha[f'R2_{c}']:.3f}" for c in camadas) + f"  ({time.time() - inicio:.0f}s)")
    tabela = pd.DataFrame(rodadas)
    resumo = {c: {k: {"media": round(float(tabela[f"{k}_{c}"].mean()), 4),
                      "desvio": round(float(tabela[f"{k}_{c}"].std(ddof=0)), 4)}
                  for k in ("R2", "MAE", "R2_intra_genero")}
              for c in camadas}
    for c in camadas:
        resumo[c]["R2_artista_conhecido"] = round(float(tabela[f"R2_{c}_artista_conhecido"].mean()), 4)
        resumo[c]["R2_artista_novo"] = round(float(tabela[f"R2_{c}_artista_novo"].mean()), 4)
    figura_camadas(resumo)
    return {"camadas": resumo, "K_artista": K_ARTISTA,
            "artista_conhecido_no_teste": round(float(tabela["artista_conhecido_no_teste"].mean()), 3),
            "por_divisao": tabela.round(4).to_dict(orient="records")}, pd.concat(previsoes)


def figura_camadas(resumo):
    nomes = {"genero": "só gênero", "genero_som": "gênero + som\n(sistema)",
             "genero_artista": "gênero + artista", "genero_som_artista": "gênero + som\n+ artista"}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(nomes)); largura = 0.38
    for i, (rotulo, chave, cor) in enumerate([("artista já visto no treino", "R2_artista_conhecido", AZUL),
                                              ("artista novo", "R2_artista_novo", LARANJA)]):
        valores = [resumo[c][chave] for c in nomes]
        barras = ax.bar(x + (i - 0.5) * largura, valores, largura * 0.92, color=cor, label=rotulo)
        for b, v in zip(barras, valores):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                    fontsize=7.5, color=TEXTO_2)
    ax.set_xticks(x, list(nomes.values()))
    ax.set(ylabel="R² no teste (média de 5 divisões)", ylim=(0, 0.8),
           title="O que cada fator acrescenta à previsão")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left")
    salvar(fig, "10_camadas_genero_som_artista.png")


# ------------------------------------------------------------------ gêneros
def parte_generos(dados, previsoes):
    print("\n[generos] perfil dos 114 gêneros")
    erro = previsoes.assign(e_gen=(previsoes.y - previsoes.genero) ** 2,
                            e_som=(previsoes.y - previsoes.genero_som) ** 2,
                            e_art=(previsoes.y - previsoes.genero_artista) ** 2)
    somas = erro.groupby("track_genre")[["e_gen", "e_som", "e_art"]].sum()
    perfil = dados.groupby("track_genre").agg(
        faixas=(ALVO, "size"), media=(ALVO, "mean"), desvio=(ALVO, "std"),
        artistas=("artista_principal", "nunique"))
    perfil["faixas_por_artista"] = perfil["faixas"] / perfil["artistas"]
    perfil["fatia_maior_artista"] = dados.groupby("track_genre")["artista_principal"].agg(
        lambda a: a.value_counts(normalize=True).iloc[0])
    perfil["R2_intra_som"] = 1 - somas["e_som"] / somas["e_gen"]
    perfil["R2_intra_artista"] = 1 - somas["e_art"] / somas["e_gen"]
    limite_plano = 6.0  # desvio-padrão da popularidade (pontos)

    def tipo(linha):
        if linha["desvio"] < limite_plano:
            return "plano"
        if linha["R2_intra_artista"] >= linha["R2_intra_som"] + 0.10:
            return "de artista"
        if linha["R2_intra_som"] >= linha["R2_intra_artista"]:
            return "de som"
        return "misto"

    perfil["tipo"] = perfil.apply(tipo, axis=1)
    figura_tipologia(perfil, limite_plano)
    contagem = perfil["tipo"].value_counts().to_dict()
    print("  tipos:", contagem)
    return {
        "limite_desvio_plano": limite_plano, "regra": (
            "plano: desvio < 6 pontos; de artista: R² intra do artista ≥ R² intra do som + 0,10; "
            "de som: R² intra do som ≥ do artista; misto: o resto"),
        "contagem_por_tipo": contagem,
        "R2_intra_mediana": {"som": round(float(perfil["R2_intra_som"].median()), 3),
                             "artista": round(float(perfil["R2_intra_artista"].median()), 3)},
        "generos_som_pior_que_media": int((perfil["R2_intra_som"] < 0).sum()),
        "generos_artista_pior_que_media": int((perfil["R2_intra_artista"] < 0).sum()),
        "correlacao_desvio_x_faixas_por_artista": round(float(
            perfil["desvio"].corr(perfil["faixas_por_artista"], method="spearman")), 3),
        "brasileiros": perfil.loc[GENEROS_BR].round(3).to_dict(orient="index"),
        "por_genero": perfil.round(3).to_dict(orient="index"),
    }


def figura_tipologia(perfil, limite_plano):
    cores = {"de artista": AZUL, "de som": LARANJA, "misto": VERDE_AGUA, "plano": CINZA}
    fig, ax = plt.subplots(figsize=(7, 5.6))
    for tipo, cor in cores.items():
        g = perfil[perfil["tipo"] == tipo]
        ax.scatter(g["R2_intra_som"], g["R2_intra_artista"], s=18 + g["desvio"] * 3, color=cor,
                   alpha=0.85, edgecolor="white", linewidth=0.6,
                   label=f"{tipo} ({len(g)})" + (f" — desvio < {limite_plano:.0f}" if tipo == "plano" else ""))
    destaque = set(GENEROS_BR) | set(perfil["R2_intra_som"].nlargest(4).index) | \
        set(perfil["R2_intra_artista"].nlargest(4).index)
    # Rótulos: desloca para baixo quem cairia em cima de um rótulo já posto.
    colocados = []
    for genero in sorted(destaque, key=lambda g: -perfil.loc[g, "R2_intra_artista"]):
        x, y = perfil.loc[genero, "R2_intra_som"], perfil.loc[genero, "R2_intra_artista"]
        deslocamento = 3
        while any(abs(x - cx) < 0.12 and abs(y - cy) < 0.025 and abs(deslocamento - cd) < 9
                  for cx, cy, cd in colocados):
            deslocamento -= 10
        colocados.append((x, y, deslocamento))
        ax.annotate(genero, (x, y), xytext=(5, deslocamento), textcoords="offset points",
                    fontsize=7, color=TEXTO,
                    arrowprops={"arrowstyle": "-", "color": TEXTO_2, "linewidth": 0.5}
                    if deslocamento < 0 else None)
    ax.axhline(0, color=TEXTO_2, linewidth=0.7)
    ax.axvline(0, color=TEXTO_2, linewidth=0.7)
    ax.plot([-1, 1], [-1, 1], color=TEXTO_2, linewidth=0.6, linestyle="--")
    lim_x = (min(-0.3, perfil["R2_intra_som"].min() - 0.05), perfil["R2_intra_som"].max() + 0.08)
    lim_y = (min(-0.3, perfil["R2_intra_artista"].min() - 0.05), perfil["R2_intra_artista"].max() + 0.08)
    ax.set(xlim=lim_x, ylim=lim_y,
           xlabel="quanto o SOM explica dentro do gênero (R² intra-gênero)",
           ylabel="quanto o ARTISTA explica dentro do gênero",
           title="Tipologia dos 114 gêneros (tamanho = variação da popularidade)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    salvar(fig, "11_tipologia_generos.png")


# ------------------------------------------------------------ contrafactual
def prever_em_blocos(modelo, X, bloco=200_000):
    return np.concatenate([np.clip(modelo.predict(X.iloc[i:i + bloco]), 0, 100)
                           for i in range(0, len(X), bloco)])


def centroides_som(treino):
    """Centro de cada gênero no espaço de som padronizado (só treino)."""
    z = treino[SOM_CONTINUO].fillna(treino[SOM_CONTINUO].median())
    media, desvio = z.mean(), z.std()
    return ((z - media) / desvio).groupby(treino["track_genre"]).mean(), media, desvio


def parte_contrafactual(dados, artefato, n_musicas=2000, n_perfis=200, n_vizinhos=5):
    print(f"\n[contrafactual] {n_musicas} músicas do teste; som de {n_perfis} músicas reais "
          f"do mesmo gênero × {n_vizinhos} gêneros vizinhos × todos os gêneros")
    rng = np.random.default_rng(SEMENTE)
    modelo = artefato["modelo"]
    itr, ite = divisao_principal(dados)
    treino, teste = dados.iloc[itr].reset_index(drop=True), dados.iloc[ite].reset_index(drop=True)
    amostra = teste.iloc[rng.choice(len(teste), n_musicas, replace=False)].reset_index(drop=True)
    p0 = prever_em_blocos(modelo, amostra[ATRIBUTOS])
    generos = sorted(dados["track_genre"].unique())

    # (a) trocar o som pelo de músicas reais do treino do mesmo gênero
    perfis = {g: grupo[SOM].sample(min(n_perfis, len(grupo)), random_state=SEMENTE)
              for g, grupo in treino.groupby("track_genre")}
    linhas = []
    for i, genero in enumerate(amostra["track_genre"]):
        linhas.append(perfis[genero].assign(track_genre=genero, _musica=i))
    cand = pd.concat(linhas, ignore_index=True)
    ps = prever_em_blocos(modelo, cand[ATRIBUTOS])
    som = pd.DataFrame({"m": cand["_musica"], "p": ps}).groupby("m")["p"].agg(["min", "max"])

    # (b) trocar o gênero, mantendo o som (todos os gêneros)
    rep = amostra.loc[amostra.index.repeat(len(generos)), ATRIBUTOS].reset_index(drop=True)
    rep["track_genre"] = np.tile(generos, len(amostra))
    pg = prever_em_blocos(modelo, rep).reshape(len(amostra), len(generos))

    # (c) só gêneros sonoramente vizinhos (centroide mais próximo do som da música)
    centro, media, desvio = centroides_som(treino)
    z = ((amostra[SOM_CONTINUO].fillna(media) - media) / desvio).to_numpy()
    dist = ((z[:, None, :] - centro.loc[generos].to_numpy()[None, :, :]) ** 2).sum(axis=2)
    proprio = np.array([generos.index(g) for g in amostra["track_genre"]])
    dist[np.arange(len(amostra)), proprio] = np.inf
    vizinhos = np.argsort(dist, axis=1)[:, :n_vizinhos]
    pv = np.take_along_axis(pg, vizinhos, axis=1)

    resultado = pd.DataFrame({
        "previsao_atual": p0,
        "som_ganho_max": som["max"].to_numpy() - p0, "som_perda_max": p0 - som["min"].to_numpy(),
        "som_amplitude": som["max"].to_numpy() - som["min"].to_numpy(),
        "genero_vizinho_ganho_max": pv.max(axis=1) - p0,
        "genero_vizinho_amplitude": np.maximum(pv.max(axis=1), p0) - np.minimum(pv.min(axis=1), p0),
        "genero_qualquer_ganho_max": pg.max(axis=1) - p0,
        "genero_qualquer_amplitude": pg.max(axis=1) - pg.min(axis=1),
    })

    # (d) cada atributo sozinho, do percentil 10 ao 90 do gênero
    oscilacao = {}
    p10 = treino.groupby("track_genre")[SOM_CONTINUO].quantile(0.10)
    p90 = treino.groupby("track_genre")[SOM_CONTINUO].quantile(0.90)
    for atributo in SOM_CONTINUO:
        baixo, alto = amostra[ATRIBUTOS].copy(), amostra[ATRIBUTOS].copy()
        baixo[atributo] = amostra["track_genre"].map(p10[atributo]).to_numpy()
        alto[atributo] = amostra["track_genre"].map(p90[atributo]).to_numpy()
        oscilacao[atributo] = float(np.mean(np.abs(prever_em_blocos(modelo, alto)
                                                   - prever_em_blocos(modelo, baixo))))
    oscilacao = dict(sorted(oscilacao.items(), key=lambda kv: -kv[1]))

    def resumo(coluna):
        s = resultado[coluna]
        return {"mediana": round(float(s.median()), 2), "p90": round(float(s.quantile(0.9)), 2),
                "media": round(float(s.mean()), 2)}

    saida = {
        "musicas": n_musicas, "perfis_de_som_por_genero": n_perfis, "generos_vizinhos": n_vizinhos,
        **{c: resumo(c) for c in resultado.columns if c != "previsao_atual"},
        "oscilacao_por_atributo_p10_p90": {k: round(v, 2) for k, v in oscilacao.items()},
        "musicas_que_ganham_mais_com_genero_vizinho_que_com_som": round(float(
            (resultado["genero_vizinho_ganho_max"] > resultado["som_ganho_max"]).mean()), 3),
    }
    for c in ["som_amplitude", "genero_vizinho_amplitude", "genero_qualquer_amplitude"]:
        print(f"  {c:<28} mediana {saida[c]['mediana']:5.1f} | p90 {saida[c]['p90']:5.1f}")
    figura_contrafactual(resultado, oscilacao)
    return saida


def figura_contrafactual(resultado, oscilacao):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                   gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.55})
    series = [("mudar o som\n(músicas reais do\nmesmo gênero)", "som_amplitude", AZUL),
              ("mudar para um\ngênero vizinho\n(som parecido)", "genero_vizinho_amplitude", VERDE_AGUA),
              ("mudar para\nqualquer gênero", "genero_qualquer_amplitude", LARANJA)]
    caixa = ax1.boxplot([resultado[c] for _, c, _ in series], orientation="vertical", widths=0.55,
                        patch_artist=True, showfliers=False, medianprops={"color": TEXTO})
    for patch, (_, _, cor) in zip(caixa["boxes"], series):
        patch.set_facecolor(cor)
        patch.set_alpha(0.85)
    for i, (_, c, _) in enumerate(series, start=1):
        ax1.text(i + 0.32, resultado[c].median(), f"{resultado[c].median():.0f}", va="center",
                 fontsize=8, color=TEXTO_2)
    ax1.set_xticks(range(1, 4), [s[0] for s in series], fontsize=8)
    ax1.set(ylabel="quanto a previsão pode variar (pontos)",
            title="Quanto dá para mover a previsão de uma música")
    ax1.grid(axis="x", visible=False)
    nomes = list(oscilacao)[::-1]
    ax2.barh(nomes, [oscilacao[n] for n in nomes], color=AZUL, height=0.65)
    for i, n in enumerate(nomes):
        ax2.text(oscilacao[n], i, f" {oscilacao[n]:.1f}", va="center", fontsize=7.5, color=TEXTO_2)
    ax2.set(xlabel="variação média da previsão (pontos)",
            title="Cada atributo sozinho, do p10 ao p90 do gênero")
    ax2.grid(axis="y", visible=False)
    ax2.tick_params(axis="y", length=0)
    salvar(fig, "12_contrafactual.png")


# ------------------------------------------------------------ gêmeos sonoros
def padronizar_som(dados):
    """Atributos contínuos de som em escala padronizada (z), para distâncias."""
    z = dados[SOM_CONTINUO].fillna(dados[SOM_CONTINUO].median())
    return (z - z.mean()) / z.std()


def vizinhos_sonoros(dados, z, indice, k=8):
    """As k faixas do mesmo gênero que soam mais parecido com `indice`,
    excluindo versões da mesma música (grupo_id). Usada pelo app."""
    linha = dados.loc[indice]
    mesmo_genero = dados.index[(dados["track_genre"] == linha["track_genre"])
                               & (dados[GRUPO] != linha[GRUPO])]
    dist = np.sqrt(((z.loc[mesmo_genero] - z.loc[indice]) ** 2).sum(axis=1))
    perto = dist.nsmallest(k).index
    return dados.loc[perto, ["artists", "track_name", "album_name", ALVO]].assign(
        distancia=dist[perto].round(3))


def vizinhos_no_genero(dados, k=10):
    """k vizinhos mais próximos de cada faixa, no espaço de som padronizado,
    dentro do mesmo gênero. Retorna (índices, distâncias) com rótulos de linha."""
    z = padronizar_som(dados)
    indices, distancias = {}, {}
    for _, grupo in dados.groupby("track_genre"):
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(grupo))).fit(z.loc[grupo.index])
        dist, idx = nn.kneighbors(z.loc[grupo.index])
        rotulos = grupo.index.to_numpy()
        # Não descarta a 1ª posição às cegas: a própria faixa (e versões com
        # áudio idêntico) sai depois, no filtro por grupo_id.
        for linha, (d, i) in enumerate(zip(dist, idx)):
            indices[rotulos[linha]] = rotulos[i]
            distancias[rotulos[linha]] = d
    return indices, distancias


def parte_gemeos(dados, k=10):
    print("\n[gemeos] vizinho sonoro mais próximo (mesmo gênero) × faixa sorteada do mesmo gênero")
    rng = np.random.default_rng(SEMENTE)
    indices, distancias = vizinhos_no_genero(dados, k)
    pop, grupo, artista = dados[ALVO], dados[GRUPO], dados["artista_principal"]
    por_genero = dados.groupby("track_genre").groups
    linhas = []
    for i in dados.index:
        candidatos = [(j, d) for j, d in zip(indices[i], distancias[i]) if grupo[j] != grupo[i]]
        outro_artista = [(j, d) for j, d in candidatos if artista[j] != artista[i]]
        if not candidatos or not outro_artista:
            continue
        mesmo_genero = por_genero[dados.at[i, "track_genre"]]
        while True:  # faixa sorteada do mesmo gênero, outra música
            s = mesmo_genero[rng.integers(len(mesmo_genero))]
            if grupo[s] != grupo[i]:
                break
        j, d = candidatos[0]
        j2, d2 = outro_artista[0]
        cinco = [jj for jj, _ in outro_artista[:5]]
        linhas.append({"i": i, "vizinho": j, "dist": d, "dif_vizinho": abs(pop[i] - pop[j]),
                       "mesmo_artista": artista[i] == artista[j],
                       "vizinho_outro_artista": j2, "dist_outro_artista": d2,
                       "dif_vizinho_outro_artista": abs(pop[i] - pop[j2]),
                       "dif_sorteada": abs(pop[i] - pop[s]),
                       "media_5_vizinhos_outro_artista": pop[cinco].mean()})
    t = pd.DataFrame(linhas)
    y = pop[t["i"]].to_numpy()
    media_gen = dados.groupby("track_genre")[ALVO].transform("mean")[t["i"]].to_numpy()
    r2_knn = r2(y, t["media_5_vizinhos_outro_artista"].to_numpy(), media_gen)

    perto = t["dist_outro_artista"] <= t["dist_outro_artista"].quantile(0.10)
    # Exemplos só com a versão mais popular de cada música (uma coletânea com
    # popularidade 1 não representa a música) e sem repetir o mesmo par.
    # Também exige nomes de música diferentes (a mesma canção creditada a outra
    # ordem de artistas não é "gêmeo") e popularidade ≥ 10 nas duas (abaixo
    # disso costuma ser uma versão rara, não a música conhecida).
    principal = (pop == pop.groupby(grupo).transform("max")) & (pop >= 10)
    nome = dados["track_name"].str.lower().str.strip()
    candidatos_ex = t[perto & (t["dif_vizinho_outro_artista"] >= 40)
                      & principal[t["i"]].to_numpy()
                      & principal[t["vizinho_outro_artista"]].to_numpy()
                      & (nome[t["i"]].to_numpy() != nome[t["vizinho_outro_artista"]].to_numpy())]
    candidatos_ex = candidatos_ex.assign(par=[frozenset((grupo[a], grupo[b])) for a, b in zip(
        candidatos_ex["i"], candidatos_ex["vizinho_outro_artista"])])
    exemplos = candidatos_ex.sort_values("dist_outro_artista").drop_duplicates("par").head(8)
    tabela_exemplos = [{
        "genero": dados.at[r.i, "track_genre"],
        "musica_a": f"{dados.at[r.i, 'artists']} — {dados.at[r.i, 'track_name']}",
        "popularidade_a": int(pop[r.i]),
        "musica_b": f"{dados.at[r.vizinho_outro_artista, 'artists']} — "
                    f"{dados.at[r.vizinho_outro_artista, 'track_name']}",
        "popularidade_b": int(pop[r.vizinho_outro_artista]),
        "distancia_sonora": round(float(r.dist_outro_artista), 3)} for r in exemplos.itertuples()]

    def med(c):
        return round(float(t[c].median()), 1)

    saida = {
        "faixas_analisadas": len(t), "k_vizinhos": k,
        "diferenca_popularidade_mediana": {
            "vizinho_sonoro_qualquer_artista": med("dif_vizinho"),
            "vizinho_sonoro_outro_artista": med("dif_vizinho_outro_artista"),
            "faixa_sorteada_mesmo_genero": med("dif_sorteada")},
        "vizinho_mais_proximo_e_do_mesmo_artista": round(float(t["mesmo_artista"].mean()), 3),
        "R2_intra_genero_media_5_vizinhos_outro_artista": round(float(r2_knn), 4),
        "pares_muito_parecidos_10pct": int(perto.sum()),
        "pares_muito_parecidos_com_diferenca_ge_30": round(float(
            (t.loc[perto, "dif_vizinho_outro_artista"] >= 30).mean()), 3),
        "exemplos": tabela_exemplos,
    }
    print("  diferença mediana de popularidade:", saida["diferenca_popularidade_mediana"])
    print(f"  vizinho mais próximo é do mesmo artista em {saida['vizinho_mais_proximo_e_do_mesmo_artista']:.0%}"
          f" | R² intra-gênero (média de 5 vizinhos de outros artistas): {r2_knn:.3f}")
    figura_gemeos(t)
    return saida


def figura_gemeos(t):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    series = [("vizinho sonoro (qualquer artista)", "dif_vizinho", AZUL),
              ("vizinho sonoro de outro artista", "dif_vizinho_outro_artista", VERDE_AGUA),
              ("faixa sorteada do mesmo gênero", "dif_sorteada", LARANJA)]
    for rotulo, coluna, cor in series:
        valores = np.sort(t[coluna].to_numpy())
        ax.plot(valores, np.arange(1, len(valores) + 1) / len(valores), color=cor, linewidth=2,
                label=f"{rotulo} (mediana {np.median(valores):.0f})")
    ax.set(xlim=(0, 60), ylim=(0, 1), xlabel="diferença de popularidade entre as duas faixas (pontos)",
           ylabel="proporção de pares",
           title="Músicas que soam parecido têm popularidade parecida?")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    salvar(fig, "13_gemeos_sonoros.png")


# ---------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parte", choices=["todas", "camadas", "generos", "contrafactual", "gemeos"],
                        default="todas")
    args = parser.parse_args()
    inicio = time.time()
    dados = carregar_dados()
    artefato = carregar_artefato()
    analise = json.loads(ARQUIVO_ANALISE.read_text(encoding="utf-8")) if ARQUIVO_ANALISE.exists() else {}

    if args.parte in ("todas", "camadas", "generos"):
        camadas, previsoes = parte_camadas(dados, artefato)
        if args.parte in ("todas", "camadas"):
            analise["camadas"] = camadas
        if args.parte in ("todas", "generos"):
            analise["generos"] = parte_generos(dados, previsoes)
    if args.parte in ("todas", "contrafactual"):
        analise["contrafactual"] = parte_contrafactual(dados, artefato)
    if args.parte in ("todas", "gemeos"):
        analise["gemeos"] = parte_gemeos(dados)

    analise["tempo_ultima_execucao_s"] = round(time.time() - inicio)
    ARQUIVO_ANALISE.write_text(json.dumps(analise, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nANÁLISE GRAVADA: {ARQUIVO_ANALISE.relative_to(PASTA_RESULTADOS.parent)}")


if __name__ == "__main__":
    main()
