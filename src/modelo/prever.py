"""Etapa 4 · Ler uma ficha de música, prever a popularidade e explicar com SHAP.

Carrega o pipeline salvo pelo treino (modelos/modelo.joblib), lê a ficha
(exemplos/ficha.json por padrão), valida cada campo explicitamente, calcula a
popularidade prevista e as contribuições SHAP de cada atributo e grava tudo
em exemplos/resultado.json, que será lido pela LLM (src/llm/processar.py).

As funções carregar_artefato(), validar_ficha() e prever() também são usadas
pela interface (app.py) e pela ferramenta chamada pela LLM.

Execução:
  python -m src.modelo.prever                                  # exemplos/ficha.json
  python -m src.modelo.prever --ficha minha.json --saida minha_previsao.json
"""
import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

from src.config import (ALVO, ARQUIVO_MODELO, ATRIBUTOS, BINARIAS, DESCRICOES, FICHA_EXEMPLO,
                        NUMERICAS, PASTA, RESULTADO_EXEMPLO)

# Limites de domínio de cada atributo numérico (definição do Spotify).
LIMITES = {
    "danceability": (0, 1), "energy": (0, 1), "speechiness": (0, 1),
    "acousticness": (0, 1), "instrumentalness": (0, 1), "liveness": (0, 1),
    "valence": (0, 1), "loudness": (-60, 5), "tempo": (30, 250),
    "duracao_min": (0.1, 60),
}

LIMITES_INTERPRETACAO = [
    "a previsão é uma estimativa do modelo, não uma garantia de sucesso",
    "SHAP descreve como ESTE modelo chegou ao número; não prova causa",
    "popularidade depende de fatores ausentes nos dados: artista, marketing, "
    "playlists, data de lançamento, viralização",
    "o modelo foi treinado com faixas do Spotify coletadas em 2022 (dataset do Kaggle)",
]


def carregar_artefato(caminho=ARQUIVO_MODELO):
    """Carrega somente um artefato criado pelo treino, com as mesmas versões."""
    if not caminho.exists():
        raise FileNotFoundError("Modelo não encontrado. Execute python -m src.modelo.treinar "
                                "(ou coloque o modelo.joblib em modelos/).")
    artefato = joblib.load(caminho)
    esperadas = {"modelo", "nome", "avaliacao", "categorias", "contexto_treino",
                 "importancia_permutacao", "versoes"}
    if not isinstance(artefato, dict) or not esperadas <= artefato.keys():
        raise ValueError("Modelo desatualizado ou incompleto. Execute python -m src.modelo.treinar de novo.")
    if artefato["versoes"] != {"pandas": pd.__version__, "sklearn": sklearn.__version__}:
        raise ValueError("Use as mesmas versões de pandas/scikit-learn do treino "
                         f"({artefato['versoes']}).")
    return artefato


def validar_ficha(ficha, artefato):
    """Validação explícita, campo a campo. Retorna a ficha normalizada."""
    if not isinstance(ficha, dict) or set(ficha) != set(ATRIBUTOS):
        faltam = sorted(set(ATRIBUTOS) - set(ficha or {}))
        sobram = sorted(set(ficha or {}) - set(ATRIBUTOS))
        raise ValueError(f"A ficha precisa ter exatamente os campos {ATRIBUTOS}. "
                         f"Faltam: {faltam}. Sobram: {sobram}.")
    limpa = {}
    for campo in NUMERICAS:
        valor = ficha[campo]
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) \
                or not math.isfinite(valor):
            raise ValueError(f"{campo}: informe um número finito.")
        minimo, maximo = LIMITES[campo]
        if not minimo <= valor <= maximo:
            raise ValueError(f"{campo}: deve estar entre {minimo} e {maximo}.")
        limpa[campo] = float(valor)
    for campo in BINARIAS:
        if type(ficha[campo]) is not int or ficha[campo] not in (0, 1):
            raise ValueError(f"{campo}: use 0 ou 1.")
        limpa[campo] = int(ficha[campo])
    categorias = artefato["categorias"]
    for campo in ["key", "time_signature"]:
        valor = ficha[campo]
        if isinstance(valor, bool) or not isinstance(valor, int) \
                or valor not in categorias[campo]:
            raise ValueError(f"{campo}: use um destes valores {categorias[campo]}.")
        limpa[campo] = valor
    genero = ficha["track_genre"]
    if not isinstance(genero, str) or genero.strip().lower() not in categorias["track_genre"]:
        raise ValueError(f"track_genre '{genero}' não existe no treino. "
                         "Veja a lista de gêneros em artefato['categorias'].")
    limpa["track_genre"] = genero.strip().lower()
    return limpa


def completar_ficha(parcial, artefato):
    """Completa uma ficha parcial com os valores típicos do gênero (treino).

    Usada pela interface e pela ferramenta da LLM, quando a pessoa descreve
    só parte da música. Retorna (ficha_completa, campos_preenchidos).
    """
    if not isinstance(parcial, dict) or "track_genre" not in parcial:
        raise ValueError("Informe pelo menos o gênero (track_genre).")
    desconhecidos = sorted(set(parcial) - set(ATRIBUTOS))
    if desconhecidos:
        raise ValueError(f"Campos desconhecidos: {desconhecidos}.")
    genero = str(parcial["track_genre"]).strip().lower()
    tipicos = artefato["contexto_treino"]["valores_tipicos_por_genero"]
    if genero not in tipicos:
        raise ValueError(f"track_genre '{genero}' não existe no treino.")
    ficha, preenchidos = {"track_genre": genero}, []
    for campo in ATRIBUTOS:
        if campo == "track_genre":
            continue
        valor = parcial.get(campo)
        if valor is None:
            valor = tipicos[genero][campo]
            preenchidos.append(campo)
        elif campo not in NUMERICAS and isinstance(valor, float) and valor.is_integer():
            valor = int(valor)  # LLMs às vezes mandam 1.0 em vez de 1
        ficha[campo] = valor
    return ficha, preenchidos


def contribuicoes_por_atributo(preparo, valores):
    """Soma as colunas one-hot de volta ao atributo original."""
    contrib = {}
    for nome, fatia in preparo.output_indices_.items():
        if nome == "remainder" or fatia.stop == fatia.start:
            continue
        colunas = dict(preparo.named_transformers_.items())[nome]
        entradas = [t[2] for t in preparo.transformers_ if t[0] == nome][0]
        if nome == "categorias":
            codificador = colunas.named_steps["codificar"]
            inicio = fatia.start
            for atributo, cats in zip(entradas, codificador.categories_):
                contrib[atributo] = float(valores[inicio:inicio + len(cats)].sum())
                inicio += len(cats)
        else:
            for atributo, v in zip(entradas, valores[fatia]):
                contrib[atributo] = float(v)
    return contrib


TONS = ["Dó", "Dó♯/Ré♭", "Ré", "Ré♯/Mi♭", "Mi", "Fá", "Fá♯/Sol♭", "Sol",
        "Sol♯/Lá♭", "Lá", "Lá♯/Si♭", "Si"]


def comparar(previsao, referencia):
    """Frase pronta com a diferença: evita a LLM errar 'acima/abaixo'."""
    diferenca = round(previsao - referencia, 1)
    if diferenca == 0:
        return f"igual à média ({referencia:.1f})"
    lado = "acima" if diferenca > 0 else "abaixo"
    return f"{abs(diferenca):.1f} pontos {lado} da média ({referencia:.1f})"


def prever(ficha, artefato):
    """Previsão + explicação SHAP de uma ficha já validada."""
    modelo = artefato["modelo"]
    preparo, estimador = modelo.named_steps["preparo"], modelo.named_steps["modelo"]
    entrada = pd.DataFrame([ficha])[ATRIBUTOS]
    bruto = float(modelo.predict(entrada)[0])
    popularidade = float(np.clip(bruto, 0, 100))

    # SHAP recebe o estimador e a mesma representação usada para prever.
    transformada = preparo.transform(entrada)
    explicador = shap.TreeExplainer(estimador)
    explicacao = explicador(transformada)
    valores = np.asarray(explicacao.values[0], dtype=float)
    base = float(np.ravel(explicacao.base_values)[0])
    if not np.isclose(base + valores.sum(), bruto, atol=1e-3):
        raise ValueError("A explicação SHAP não reconstrói a previsão.")
    contrib = contribuicoes_por_atributo(preparo, valores)
    contrib = dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))

    contexto = artefato["contexto_treino"]
    generos = contexto["popularidade_media_por_genero"]
    ranking = sorted(generos, key=lambda g: -generos[g]["media"])
    genero = ficha["track_genre"]
    avaliacao = artefato["avaliacao"]
    media_genero = generos[genero]["media"]
    media_geral = contexto["popularidade_media"]
    return {
        "versao": 1,
        "atributos": ficha,
        # Fatos já calculados pelo programa: a LLM só repete, não deduz.
        "atributos_legiveis": {
            "tonalidade": TONS[ficha["key"]],
            "modo": "maior" if ficha["mode"] == 1 else "menor",
            "compasso": f"{ficha['time_signature']}/4",
            "conteudo_explicito": "sim" if ficha["explicit"] == 1 else "não",
        },
        "descricao_atributos": DESCRICOES,
        "previsao": {
            "popularidade_prevista": round(popularidade, 2),
            "escala": "0 a 100 (índice de popularidade do Spotify)",
            "erro_medio_absoluto_no_teste": avaliacao["teste"]["MAE"],
            "intervalo_da_previsao": [
                round(max(0.0, popularidade - avaliacao["teste"]["MAE"]), 1),
                round(min(100.0, popularidade + avaliacao["teste"]["MAE"]), 1)],
            "intervalo_da_previsao_significa": "previsão ± erro médio absoluto do "
                "modelo no teste (não é a faixa de popularidade do gênero)",
            "modelo": artefato["nome"],
        },
        "contexto_treino": {
            "popularidade_media_geral": media_geral,
            "popularidade_media_do_genero": media_genero,
            "previsao_comparada_a_media_do_genero": comparar(popularidade, media_genero),
            "previsao_comparada_a_media_geral": comparar(popularidade, media_geral),
            "faixas_do_genero_no_treino": generos[genero]["faixas"],
            "posicao_do_genero": f"{ranking.index(genero) + 1}º de {len(ranking)} gêneros "
                                 "por popularidade média",
        },
        "explicacao_shap": {
            "saida_explicada": "popularidade prevista (antes de limitar a 0..100)",
            "metodo": "shap.TreeExplainer; one-hot somado por atributo original",
            "valor_base": round(base, 3),
            "contribuicoes_por_atributo": {k: round(v, 3) for k, v in contrib.items()},
            "soma_reconstruida": round(float(base + valores.sum()), 3),
        },
        "importancia_global_permutacao": artefato["importancia_permutacao"],
        "avaliacao_teste": avaliacao,
        "origem": artefato["origem"],
        "versoes": {**artefato["versoes"], "shap": shap.__version__},
        "limites": LIMITES_INTERPRETACAO,
    }


def ficha_de_linha(linha, artefato):
    """Ficha a partir de uma faixa real do dataset (linha do CSV limpo).

    Valores inválidos que viraram ausentes em preparar.py (tempo 0, compasso
    0/1) recebem o valor típico do gênero. Retorna (ficha, campos_preenchidos).
    """
    parcial = {"track_genre": linha["track_genre"]}
    for campo in ATRIBUTOS:
        if campo == "track_genre":
            continue
        valor = linha[campo]
        if pd.isna(valor):
            continue  # completar_ficha preenche
        parcial[campo] = float(valor) if campo in NUMERICAS else int(valor)
    ficha, preenchidos = completar_ficha(parcial, artefato)
    return validar_ficha(ficha, artefato), preenchidos


def anexar_musica_real(resultado, linha):
    """Acrescenta ao resultado a identidade e a popularidade real da faixa,
    com a frase de erro já calculada (a LLM não decide acima/abaixo)."""
    previsto = resultado["previsao"]["popularidade_prevista"]
    real = int(linha[ALVO])
    erro = round(previsto - real, 1)
    if erro == 0:
        frase = f"a previsão ({previsto:.1f}) acertou a popularidade real ({real})"
    else:
        frase = (f"a previsão ({previsto:.1f}) ficou {abs(erro):.1f} pontos "
                 f"{'acima' if erro > 0 else 'abaixo'} da popularidade real ({real})")
    return {**resultado, "musica_real": {
        "artista": linha["artists"].replace(";", ", "), "musica": linha["track_name"],
        "album": linha["album_name"], "popularidade_real": real,
        "comparacao_com_a_real": frase,
        "observacao": "o modelo não usa o nome do artista; ele só vê gênero e som"}}


def comparar_resultados(original, modificado):
    """Fatos prontos sobre uma mudança "e se?" (a LLM só redige a partir deles)."""
    p0 = original["previsao"]["popularidade_prevista"]
    p1 = modificado["previsao"]["popularidade_prevista"]
    mudancas = []
    for campo in ATRIBUTOS:
        antes, depois = original["atributos"][campo], modificado["atributos"][campo]
        if antes != depois:
            if campo == "key":
                antes, depois = TONS[antes], TONS[depois]
            elif campo in ("explicit", "mode"):
                nomes = ({0: "não", 1: "sim"} if campo == "explicit" else {0: "menor", 1: "maior"})
                antes, depois = nomes[antes], nomes[depois]
            elif isinstance(antes, float):
                antes, depois = round(antes, 3), round(depois, 3)
            mudancas.append({"atributo": campo, "de": antes, "para": depois})
    c0 = original["explicacao_shap"]["contribuicoes_por_atributo"]
    c1 = modificado["explicacao_shap"]["contribuicoes_por_atributo"]
    delta = {a: round(c1[a] - c0[a], 2) for a in c0}
    delta = dict(sorted(((a, v) for a, v in delta.items() if abs(v) >= 0.05),
                        key=lambda kv: -abs(kv[1]))[:6])
    diferenca = round(p1 - p0, 1)
    if diferenca == 0:
        frase = f"a previsão não mudou ({p0:.1f})"
    else:
        frase = (f"a previsão {'subiu' if diferenca > 0 else 'desceu'} {abs(diferenca):.1f} "
                 f"pontos, de {p0:.1f} para {p1:.1f}")
    return {
        "mudancas_feitas": mudancas,
        "previsao_antes": round(p0, 1), "previsao_depois": round(p1, 1),
        "efeito_na_previsao": frase,
        "maiores_variacoes_shap": delta,
        "maiores_variacoes_shap_significa": (
            "quanto a contribuição SHAP de cada atributo mudou (pontos); positivo = passou "
            "a puxar a previsão mais para cima"),
        "genero_antes": original["atributos"]["track_genre"],
        "genero_depois": modificado["atributos"]["track_genre"],
        "media_do_genero_depois": modificado["contexto_treino"]["popularidade_media_do_genero"],
        "limites": ["mostra como ESTE modelo reage à mudança; não garante que a música "
                    "real mudaria de popularidade", LIMITES_INTERPRETACAO[2]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ficha", default=str(FICHA_EXEMPLO), help="JSON de entrada")
    parser.add_argument("--saida", default=str(RESULTADO_EXEMPLO), help="JSON de saída")
    args = parser.parse_args()

    artefato = carregar_artefato()
    with open(args.ficha, encoding="utf-8") as arquivo:
        ficha = validar_ficha(json.load(arquivo), artefato)
    pacote = prever(ficha, artefato)

    texto = json.dumps(pacote, ensure_ascii=False, indent=2, allow_nan=False)
    saida = Path(args.saida)
    saida.write_text(texto, encoding="utf-8")
    assert json.loads(saida.read_text(encoding="utf-8")) == pacote  # gravou e reabriu

    p = pacote["previsao"]
    print(f"Popularidade prevista: {p['popularidade_prevista']:.1f} "
          f"(± erro médio: {p['intervalo_da_previsao'][0]}–{p['intervalo_da_previsao'][1]}, "
          f"modelo {p['modelo']})")
    print("Contribuições SHAP (pontos de popularidade):")
    print(f"  {'valor base':<18} {pacote['explicacao_shap']['valor_base']:8.2f}")
    for atributo, v in pacote["explicacao_shap"]["contribuicoes_por_atributo"].items():
        print(f"  {atributo:<18} {v:+8.2f}")
    print("RESULTADO GRAVADO:", saida.resolve().relative_to(PASTA)
          if saida.resolve().is_relative_to(PASTA) else saida)


if __name__ == "__main__":
    main()
