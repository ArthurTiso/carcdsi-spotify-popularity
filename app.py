"""Etapa 6 · Interface de demonstração (Streamlit).

Quatro abas:
  1. Explorar músicas - escolha uma música real do conjunto de teste (nunca
                   vista no treino), compare a popularidade real com a prevista,
                   simule mudanças ("e se?") e veja músicas que soam parecido.
  2. Formulário  - escolha o gênero e os atributos, veja a previsão e o SHAP,
                   peça a explicação da LLM e converse sobre o resultado.
  3. Assistente  - descreva a música em texto; a LLM chama o modelo de ML
                   (tool calling) e explica o resultado.
  4. Sobre       - métricas dos modelos e figuras da análise.

Execução (na raiz do projeto):  streamlit run app.py
O código do sistema fica em src/; este arquivo só monta a interface.
(Para as funções de LLM, configure NVIDIA_API_KEY no mesmo terminal antes.)
"""
import json
import os

import streamlit as st

import numpy as np

from src.llm import processar
from src.analise.analisar import padronizar_som, vizinhos_sonoros
from src.config import ALVO, ARQUIVO_METRICAS, DESCRICOES, PASTA_FIGURAS
from src.graficos import AZUL, TEXTO_2, VERMELHO
from src.modelo.prever import (TONS, anexar_musica_real, carregar_artefato, comparar_resultados,
                    ficha_de_linha, prever, validar_ficha)
from src.modelo.treinar import carregar_dados, divisao_principal

# Músicas conhecidas do conjunto de teste, sugeridas quando a busca está vazia.
SUGESTOES = [("Frank Ocean", "Lost"), ("Billie Eilish", "idontwannabeyouanymore"),
             ("Rammstein", "Rosenrot"), ("Arctic Monkeys", "Star Treatment"),
             ("Anitta", "Downtown"), ("Jorge & Mateus", "Amor Covarde")]

CONTROLES = {  # campo: (rótulo, mínimo, máximo, passo)
    "danceability": ("Dançabilidade", 0.0, 1.0, 0.01),
    "energy": ("Energia", 0.0, 1.0, 0.01),
    "valence": ("Positividade (valence)", 0.0, 1.0, 0.01),
    "acousticness": ("Acústica", 0.0, 1.0, 0.01),
    "instrumentalness": ("Instrumental", 0.0, 1.0, 0.01),
    "speechiness": ("Presença de fala", 0.0, 1.0, 0.01),
    "liveness": ("Ao vivo (liveness)", 0.0, 1.0, 0.01),
    "loudness": ("Volume médio (dB)", -40.0, 2.0, 0.1),
    "tempo": ("Andamento (BPM)", 40.0, 220.0, 1.0),
    "duracao_min": ("Duração (min)", 0.5, 12.0, 0.1),
}

st.set_page_config(page_title="Popularidade no Spotify", page_icon="🎵", layout="wide")


@st.cache_resource
def artefato_cacheado():
    return carregar_artefato()


@st.cache_resource
def cliente_llm():
    """Cliente da LLM ou None se a chave não estiver configurada."""
    try:
        return processar.configurar_cliente()
    except ValueError:
        return None


def grafico_shap(resultado):
    """Barras SHAP em Vega-Lite: desenhadas no navegador (sem arquivo de imagem
    temporário, que às vezes chegava quebrado após atualizar a página)."""
    shap_ = resultado["explicacao_shap"]
    contrib = list(shap_["contribuicoes_por_atributo"].items())[:10]
    valores = [{"atributo": a, "valor": round(v, 2), "ordem": n,
                "efeito": "aumenta" if v >= 0 else "diminui", "rotulo": f"{v:+.1f}"}
               for n, (a, v) in enumerate(contrib)]
    limite = max(abs(v) for _, v in contrib) * 1.3 or 1
    # Ordem explícita (maior |contribuição| no topo): ordenar por campo em cada
    # camada filtrada embaralhava o eixo e escondia rótulos.
    eixo_y = {"field": "atributo", "type": "nominal", "sort": [a for a, _ in contrib],
              "title": None, "axis": {"ticks": False, "domain": False, "labelColor": TEXTO_2,
                                      "labelLimit": 160, "labelOverlap": False}}
    eixo_x = {"field": "valor", "type": "quantitative", "scale": {"domain": [-limite, limite]},
              "title": "pontos de popularidade (SHAP)",
              "axis": {"grid": True, "gridColor": "#e4e3df", "labelColor": TEXTO_2,
                       "titleColor": TEXTO_2}}
    return {
        "title": {"text": f"Partindo da média {shap_['valor_base']:.1f}: o que somou e o que tirou",
                  "anchor": "start", "fontSize": 13},
        "data": {"values": valores}, "height": {"step": 26}, "width": 520,
        "layer": [
            {"mark": {"type": "bar", "cornerRadiusEnd": 3},
             "encoding": {"y": eixo_y, "x": eixo_x,
                          "color": {"field": "efeito", "legend": None,
                                    "scale": {"domain": ["aumenta", "diminui"],
                                              "range": [AZUL, VERMELHO]}},
                          "tooltip": [{"field": "atributo", "title": "atributo"},
                                      {"field": "valor", "title": "pontos (SHAP)"}]}},
            {"transform": [{"filter": "datum.valor >= 0"}],
             "mark": {"type": "text", "align": "left", "dx": 4, "color": TEXTO_2},
             "encoding": {"y": eixo_y, "x": eixo_x, "text": {"field": "rotulo"}}},
            {"transform": [{"filter": "datum.valor < 0"}],
             "mark": {"type": "text", "align": "right", "dx": -4, "color": TEXTO_2},
             "encoding": {"y": eixo_y, "x": eixo_x, "text": {"field": "rotulo"}}},
            {"mark": {"type": "rule", "color": TEXTO_2}, "data": {"values": [{"x": 0}]},
             "encoding": {"x": {"field": "x", "type": "quantitative"}}},
        ],
        "config": {"view": {"stroke": None}},
    }


def mostrar_shap(resultado):
    st.vega_lite_chart(grafico_shap(resultado), width="content")


def mostrar_resultado(resultado, preenchidos=None):
    p, ctx = resultado["previsao"], resultado["contexto_treino"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Popularidade prevista", f"{p['popularidade_prevista']:.1f}",
              help="Escala 0–100 do Spotify")
    c2.metric("Intervalo (± erro médio)",
              f"{p['intervalo_da_previsao'][0]:.0f} – {p['intervalo_da_previsao'][1]:.0f}",
              help=p["intervalo_da_previsao_significa"])
    c3.metric(f"Média do gênero '{resultado['atributos']['track_genre']}'",
              f"{ctx['popularidade_media_do_genero']:.1f}",
              delta=f"{p['popularidade_prevista'] - ctx['popularidade_media_do_genero']:+.1f}",
              help=ctx["posicao_do_genero"])
    mostrar_shap(resultado)
    if preenchidos:
        st.caption("Preenchidos com o valor típico do gênero: " + ", ".join(preenchidos))
    with st.expander("Resultado completo (JSON enviado à LLM)"):
        st.json(processar.resumo_para_llm(resultado))


def aviso_llm():
    st.info("Para usar a LLM, configure a variável **NVIDIA_API_KEY** no terminal "
            "e reinicie o app (veja o README).")


def chamar_llm(mensagens):
    """Chama a LLM e devolve o texto, ou None (com aviso) se não for possível."""
    llm = cliente_llm()
    if llm is None:
        aviso_llm()
        return None
    cliente, modelo = llm
    with st.spinner(f"Consultando {modelo}..."):
        try:
            return processar.responder(cliente, modelo, mensagens).content or ""
        except Exception as erro:  # sem expor o corpo da resposta do provedor
            st.error("Chamada não concluída: " + type(erro).__name__)
            return None


# --------------------------------------------------------- explorar músicas
@st.cache_resource
def dados_explorar():
    """Dataset limpo, índices do teste (mesma divisão do treino) e som padronizado."""
    dados = carregar_dados()
    _, teste = divisao_principal(dados)
    return dados, dados.index[teste], padronizar_som(dados)


def rotulo_musica(dados, i):
    linha = dados.loc[i]
    return (f"{linha['artists'].replace(';', ', ')} — {linha['track_name']} "
            f"({linha['track_genre']} · real {int(linha[ALVO])})")


def escolher_musica(dados, teste):
    """Busca por nome/artista entre as músicas do teste, ou sorteio."""
    c1, c2 = st.columns([4, 1])
    busca = c1.text_input("Buscar música ou artista (só músicas do conjunto de teste)",
                          placeholder="ex.: Frank Ocean, Rammstein, Anitta")
    if c2.button("🎲 Sortear", width="stretch"):
        st.session_state.explorar_sorteio = int(np.random.default_rng().choice(teste))
    base = dados.loc[teste]
    if busca.strip():
        termo = busca.strip().lower()
        achados = base[base["artists"].str.lower().str.contains(termo, regex=False)
                       | base["track_name"].str.lower().str.contains(termo, regex=False)]
        opcoes = achados.sort_values(ALVO, ascending=False).index[:60].tolist()
        if not opcoes:
            st.warning("Nenhuma música do conjunto de teste com esse nome ou artista.")
            return None
    else:
        opcoes = [base.index[(base["artists"] == a) & (base["track_name"] == m)][0]
                  for a, m in SUGESTOES
                  if ((base["artists"] == a) & (base["track_name"] == m)).any()]
    sorteada = st.session_state.get("explorar_sorteio")
    if sorteada is not None and sorteada not in opcoes:
        opcoes = [sorteada] + opcoes
    indice = opcoes.index(sorteada) if sorteada in opcoes else 0
    return st.selectbox("Música", opcoes, index=indice,
                        format_func=lambda i: rotulo_musica(dados, i))


def resultado_da_musica(dados, i, artefato):
    """Previsão da música real (guardada na sessão para não recalcular)."""
    cache = st.session_state.setdefault("explorar_cache", {})
    if i not in cache:
        ficha, preenchidos = ficha_de_linha(dados.loc[i], artefato)
        cache[i] = (ficha, preenchidos, anexar_musica_real(prever(ficha, artefato), dados.loc[i]))
    return cache[i]


def simulador_e_se(i, ficha, artefato):
    """Controles começando nos valores reais. Devolve a ficha modificada."""
    generos = artefato["categorias"]["track_genre"]
    nova = dict(ficha)
    nova["track_genre"] = st.selectbox("Gênero", generos, index=generos.index(ficha["track_genre"]),
                                       key=f"x_genero_{i}")
    colunas = st.columns(2)
    for n, (campo, (rotulo, minimo, maximo, passo)) in enumerate(CONTROLES.items()):
        real = ficha[campo]
        inicial = float(min(max(real, minimo), maximo))
        valor = colunas[n % 2].slider(rotulo, minimo, maximo, value=inicial, step=passo,
                                      key=f"x_{campo}_{i}", help=DESCRICOES[campo])
        # Só conta como mudança se o controle se afastou do valor real
        # (valores fora da faixa do controle aparecem no limite dele).
        nova[campo] = real if abs(valor - inicial) < passo / 2 else float(valor)
    c1, c2, c3, c4 = st.columns(4)
    nova["explicit"] = int(c1.toggle("Conteúdo explícito", value=bool(ficha["explicit"]),
                                     key=f"x_explicit_{i}"))
    nova["mode"] = int(c2.toggle("Modo maior", value=bool(ficha["mode"]), key=f"x_mode_{i}"))
    nova["key"] = c3.selectbox("Tonalidade", range(12), index=ficha["key"],
                               format_func=lambda k: TONS[k], key=f"x_key_{i}")
    compassos = artefato["categorias"]["time_signature"]
    nova["time_signature"] = c4.selectbox("Compasso", compassos,
                                          index=compassos.index(ficha["time_signature"]),
                                          format_func=lambda t: f"{t}/4", key=f"x_ts_{i}")
    return nova


def aba_explorar(artefato):
    st.write("Escolha uma **música real** que o modelo nunca viu no treino, compare a "
             "popularidade real com a prevista e teste mudanças: o que o modelo faria se "
             "ela soasse diferente, ou se fosse de outro gênero?")
    dados, teste, z = dados_explorar()
    i = escolher_musica(dados, teste)
    if i is None:
        return
    linha = dados.loc[i]
    ficha, preenchidos, resultado = resultado_da_musica(dados, i, artefato)
    real, previsto = int(linha[ALVO]), resultado["previsao"]["popularidade_prevista"]

    st.subheader(f"{linha['track_name']} — {linha['artists'].replace(';', ', ')}")
    st.caption(f"Álbum: {linha['album_name']} · gênero: {linha['track_genre']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Popularidade real", real)
    c2.metric("Prevista pelo modelo", f"{previsto:.1f}", delta=f"{previsto - real:+.1f} vs. real",
              delta_color="off", help="O modelo vê só o gênero e o som, nunca o artista.")
    c3.metric(f"Média do gênero '{linha['track_genre']}'",
              f"{resultado['contexto_treino']['popularidade_media_do_genero']:.1f}")
    mostrar_shap(resultado)
    if preenchidos:
        st.caption("Valor inválido no dataset, preenchido com o típico do gênero: "
                   + ", ".join(preenchidos))
    relatos = st.session_state.setdefault("explorar_relatos", {})
    if i not in relatos and st.button("Explicar esta previsão com a LLM", key=f"rel_{i}"):
        texto = chamar_llm(processar.montar_mensagens_relato(resultado))
        if texto is not None:
            relatos[i] = texto
    if i in relatos:
        st.chat_message("assistant").markdown(relatos[i])

    st.divider()
    st.subheader("E se…?")
    st.caption("Os controles começam com os valores reais da música. Mude o som ou o gênero.")
    nova = simulador_e_se(i, ficha, artefato)
    if nova == ficha:
        st.info("Mude algum controle para ver como o modelo reage.")
    else:
        try:
            modificado = prever(validar_ficha(nova, artefato), artefato)
        except ValueError as erro:
            st.error(str(erro))
            modificado = None
        if modificado:
            comparacao = comparar_resultados(resultado, modificado)
            novo = modificado["previsao"]["popularidade_prevista"]
            m1, m2 = st.columns(2)
            m1.metric("Nova previsão", f"{novo:.1f}", delta=f"{novo - previsto:+.1f}")
            m2.metric("Mudanças", len(comparacao["mudancas_feitas"]))
            st.write("; ".join(f"**{m['atributo']}**: {m['de']} → {m['para']}"
                               for m in comparacao["mudancas_feitas"]))
            chave = (i, tuple(sorted(nova.items())))
            explicacoes = st.session_state.setdefault("explorar_e_se", {})
            if chave not in explicacoes and st.button("Explicar a mudança com a LLM"):
                texto = chamar_llm(processar.montar_mensagens_comparacao(comparacao))
                if texto is not None:
                    explicacoes[chave] = texto
            if chave in explicacoes:
                st.chat_message("assistant").markdown(explicacoes[chave])

    st.divider()
    st.subheader("Músicas que soam como esta")
    vizinhas = vizinhos_sonoros(dados, z, i, k=8)
    pops = vizinhas[ALVO]
    st.write(f"As 8 músicas do mesmo gênero com som mais parecido têm popularidade de "
             f"**{pops.min()} a {pops.max()}** (mediana {pops.median():.0f}); esta tem **{real}**. "
             "Som parecido não garante popularidade parecida.")
    st.dataframe(vizinhas.rename(columns={"artists": "Artista", "track_name": "Música",
                                          "album_name": "Álbum", ALVO: "Popularidade",
                                          "distancia": "Distância sonora"})
                 .assign(Artista=lambda t: t["Artista"].str.replace(";", ", ")),
                 hide_index=True, width="stretch")


# ------------------------------------------------------------------ páginas
def aba_formulario(artefato):
    generos = artefato["categorias"]["track_genre"]
    tipicos = artefato["contexto_treino"]["valores_tipicos_por_genero"]
    genero = st.selectbox("Gênero", generos, index=generos.index("pop"))
    # Ao trocar de gênero, os controles voltam aos valores típicos dele.
    if st.session_state.get("genero_form") != genero:
        st.session_state.genero_form = genero
        for campo in CONTROLES:
            _, minimo, maximo, _ = CONTROLES[campo]
            st.session_state[f"f_{campo}"] = float(min(max(tipicos[genero][campo], minimo), maximo))
        for campo in ["key", "time_signature"]:
            st.session_state[f"f_{campo}"] = tipicos[genero][campo]
        for campo in ["explicit", "mode"]:
            st.session_state[f"f_{campo}"] = bool(tipicos[genero][campo])
    st.caption("Os controles começam com os valores típicos (medianas) do gênero no treino.")

    colunas = st.columns(2)
    ficha = {"track_genre": genero}
    for i, (campo, (rotulo, minimo, maximo, passo)) in enumerate(CONTROLES.items()):
        ficha[campo] = colunas[i % 2].slider(rotulo, minimo, maximo, step=passo,
                                             key=f"f_{campo}",
                                             help=DESCRICOES[campo])
    c1, c2, c3, c4 = st.columns(4)
    ficha["explicit"] = int(c1.toggle("Conteúdo explícito", key="f_explicit"))
    ficha["mode"] = int(c2.toggle("Modo maior", key="f_mode"))
    ficha["key"] = c3.selectbox("Tonalidade", range(12), format_func=lambda k: TONS[k],
                                key="f_key")
    ficha["time_signature"] = c4.selectbox("Compasso",
                                           artefato["categorias"]["time_signature"],
                                           format_func=lambda t: f"{t}/4",
                                           key="f_time_signature")

    if st.button("Prever popularidade", type="primary"):
        try:
            ficha = validar_ficha(ficha, artefato)
            st.session_state.resultado_form = prever(ficha, artefato)
            st.session_state.chat_form = None
        except ValueError as erro:
            st.error(str(erro))
    resultado = st.session_state.get("resultado_form")
    if not resultado:
        return
    st.divider()
    mostrar_resultado(resultado)

    st.subheader("Explicação com IA")
    llm = cliente_llm()
    if llm is None:
        aviso_llm()
        return
    cliente, modelo = llm
    if st.session_state.get("chat_form") is None and st.button("Explicar com a LLM"):
        mensagens = processar.montar_mensagens_relato(resultado)
        with st.spinner(f"Consultando {modelo}..."):
            try:
                resposta = processar.responder(cliente, modelo, mensagens).content or ""
            except Exception as erro:  # sem expor o corpo da resposta do provedor
                st.error("Chamada não concluída: " + type(erro).__name__)
                return
        mensagens.append({"role": "assistant", "content": resposta})
        st.session_state.chat_form = mensagens
        st.rerun()  # redesenha sem o botão, já com a explicação
    mensagens = st.session_state.get("chat_form")
    if not mensagens:
        return
    for m in mensagens[2:]:
        st.chat_message(m["role"]).markdown(m["content"])
    if pergunta := st.chat_input("Pergunte sobre esta previsão"):
        with st.spinner("Pensando..."):
            try:
                processar.responder_chat(cliente, modelo, mensagens, pergunta)
            except Exception as erro:
                st.error("Chamada não concluída: " + type(erro).__name__)
        st.rerun()


def aba_assistente(artefato):
    st.write("Descreva a música com suas palavras. A LLM converte a descrição em "
             "atributos, **executa o modelo de ML** (tool calling) e explica o resultado.")
    llm = cliente_llm()
    if llm is None:
        aviso_llm()
        return
    cliente, modelo = llm
    if "historico_assistente" not in st.session_state:
        st.session_state.historico_assistente = [
            {"role": "system", "content": processar.REGRA_ASSISTENTE}]
        st.session_state.turnos = []
    if st.button("Nova conversa"):
        del st.session_state["historico_assistente"]
        st.rerun()
    for turno in st.session_state.turnos:
        st.chat_message("user").markdown(turno["pedido"])
        with st.chat_message("assistant"):
            if turno["resultado"]:
                mostrar_resultado(turno["resultado"])
            st.markdown(turno["resposta"])
    exemplo = "Ex.: um sertanejo romântico, acústico e meio triste, com 3 minutos e meio"
    if pedido := st.chat_input(exemplo):
        with st.spinner(f"Consultando {modelo} e o modelo de ML..."):
            try:
                resposta, resultado = processar.responder_assistente(
                    cliente, modelo, st.session_state.historico_assistente, pedido,
                    artefato, processar.definir_ferramentas(artefato))
            except Exception as erro:
                st.error("Chamada não concluída: " + type(erro).__name__)
                return
        st.session_state.turnos.append({"pedido": pedido, "resposta": resposta,
                                        "resultado": resultado})
        st.rerun()


def aba_sobre(artefato):
    avaliacao = artefato["avaliacao"]
    st.write(f"**Modelo escolhido:** {artefato['nome']} · {avaliacao['divisao']} · "
             f"{avaliacao['validacao_cruzada']} · popularidade zero "
             f"{avaliacao['popularidade_zero']}.")
    caminho = ARQUIVO_METRICAS
    if caminho.exists():
        metricas = json.loads(caminho.read_text(encoding="utf-8"))
        tabela = {nome: {"RMSE (validação cruzada)": m["cv_rmse"],
                         "MAE": m["teste"]["MAE"], "MSE": m["teste"]["MSE"],
                         "RMSE": m["teste"]["RMSE"], "R²": m["teste"]["R2"]}
                  for nome, m in metricas["modelos"].items()}
        st.caption("Métricas no conjunto de teste; RMSE da validação cruzada no treino.")
        st.dataframe(tabela, width="stretch")
    for figura in sorted(PASTA_FIGURAS.glob("*.png")):
        st.image(str(figura), caption=figura.stem.replace("_", " "), width=700)


def main():
    st.title("🎵 Previsão de popularidade no Spotify")
    st.caption("Projeto final CARCDSI · Machine Learning + LLM · dados: Spotify Tracks "
               "Dataset (Kaggle)")
    try:
        artefato = artefato_cacheado()
    except (FileNotFoundError, ValueError) as erro:
        st.error(str(erro))
        st.stop()
    with st.sidebar:
        t = artefato["avaliacao"]["teste"]
        st.header("Modelo")
        st.write(f"**{artefato['nome']}**")
        st.write(f"R² = {t['R2']:.3f} · MAE = {t['MAE']:.1f} · RMSE = {t['RMSE']:.1f}")
        st.caption("Métricas no conjunto de teste (faixas nunca vistas no treino).")
        st.header("LLM")
        llm = cliente_llm()
        st.write(f"`{llm[1]}`" if llm else "não configurada")
        if os.getenv("LLM_BASE_URL"):
            st.caption(f"Serviço: {os.getenv('LLM_BASE_URL')}")
    aba0, aba1, aba2, aba3 = st.tabs(["Explorar músicas", "Formulário",
                                      "Assistente (texto livre)", "Sobre o modelo"])
    with aba0:
        aba_explorar(artefato)
    with aba1:
        aba_formulario(artefato)
    with aba2:
        aba_assistente(artefato)
    with aba3:
        aba_sobre(artefato)


main()
