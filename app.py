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
O código do sistema fica em src/; este arquivo só monta as telas. Os componentes
visuais e o CSS ficam em src/interface/, e as cores em .streamlit/config.toml.
(Para as funções de LLM, configure NVIDIA_API_KEY no mesmo terminal antes.)
"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from src.llm import processar
from src.analise.analisar import padronizar_som, vizinhos_sonoros
from src.config import ALVO, ARQUIVO_METRICAS, DADOS_LIMPOS, DESCRICOES, PASTA_FIGURAS
from src.dados import preparar
from src.interface.componentes import (NOMES, aplicar_estilo, br, cabecalho, grupo, lista_mudancas,
                                       mostrar_shap, painel, secao, vazio)
from src.modelo.prever import (TONS, anexar_musica_real, carregar_artefato, comparar_resultados,
                    ficha_de_linha, prever, validar_ficha)
from src.modelo.treinar import carregar_dados, divisao_principal

# Músicas conhecidas do conjunto de teste, sugeridas quando a busca está vazia.
SUGESTOES = [("Frank Ocean", "Lost"), ("Billie Eilish", "idontwannabeyouanymore"),
             ("Rammstein", "Rosenrot"), ("Arctic Monkeys", "Star Treatment"),
             ("Anitta", "Downtown"), ("Jorge & Mateus", "Amor Covarde")]

CONTROLES = {  # campo: (rótulo, mínimo, máximo, passo, formato)
    "danceability": ("Dançabilidade", 0.0, 1.0, 0.01, "%.2f"),
    "energy": ("Energia", 0.0, 1.0, 0.01, "%.2f"),
    "tempo": ("Andamento (BPM)", 40.0, 220.0, 1.0, "%.0f"),
    "loudness": ("Volume médio (dB)", -40.0, 2.0, 0.1, "%.1f"),
    "valence": ("Positividade", 0.0, 1.0, 0.01, "%.2f"),
    "acousticness": ("Acústica", 0.0, 1.0, 0.01, "%.2f"),
    "instrumentalness": ("Instrumental", 0.0, 1.0, 0.01, "%.2f"),
    "speechiness": ("Presença de fala", 0.0, 1.0, 0.01, "%.2f"),
    "liveness": ("Ao vivo", 0.0, 1.0, 0.01, "%.2f"),
    "duracao_min": ("Duração (min)", 0.5, 12.0, 0.1, "%.1f"),
}
GRUPOS = {  # como os controles deslizantes são organizados na tela
    "Ritmo e energia": ["danceability", "energy", "tempo", "loudness"],
    "Clima e voz": ["valence", "acousticness", "instrumentalness", "speechiness"],
    "Gravação e estrutura": ["liveness", "duracao_min"],
}
FIGURAS = {  # aba: números das figuras em resultados/figuras
    "Fatores da popularidade": range(10, 100),
    "Desempenho dos modelos": range(6, 10),
    "Dados": range(0, 6),
}
AVATARES = {"user": ":material/person:", "assistant": ":material/auto_awesome:"}
EXEMPLOS_ASSISTENTE = [
    "Um sertanejo romântico, acústico e meio triste, com 3 minutos e meio",
    "Um pop dançante e alegre, bem produzido, a 120 BPM",
    "Um metal pesado e acelerado, quase sem voz",
]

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


def marca_genero(resultado):
    ctx = resultado["contexto_treino"]
    return ("genero", f"Média de {resultado['atributos']['track_genre']}",
            ctx["popularidade_media_do_genero"], 1,
            ctx["posicao_do_genero"].removesuffix(" por popularidade média"))


def mostrar_resultado(resultado, titulo="Popularidade estimada"):
    """Painel da previsão, SHAP e JSON (formulário e assistente)."""
    p, ctx = resultado["previsao"], resultado["contexto_treino"]
    previsto = p["popularidade_prevista"]
    diferenca = previsto - ctx["popularidade_media_do_genero"]
    painel(titulo, f"Gênero: {resultado['atributos']['track_genre']}",
           [("prevista", "Prevista", previsto, 1, f"{br(diferenca, 1, True)} vs. gênero"),
            marca_genero(resultado)], faixa=p["intervalo_da_previsao"], compacto=True)
    mostrar_shap(resultado)
    with st.expander("Resultado completo (JSON enviado à LLM)"):
        st.json(processar.resumo_para_llm(resultado))


def desenhar_controles(artefato, chave, valores=None):
    """Controles dos atributos (exceto gênero), agrupados por assunto.

    chave: função campo -> chave do widget. valores: valores iniciais; sem eles,
    vale o que estiver em st.session_state.
    """
    compassos = artefato["categorias"]["time_signature"]
    ficha = {}

    def inicio(campo, nome="value", converter=lambda v: v):
        return {} if valores is None else {nome: converter(valores[campo])}

    for titulo, campos in GRUPOS.items():
        grupo(titulo)
        colunas = st.columns(2, gap="medium")
        for n, campo in enumerate(campos):
            rotulo, minimo, maximo, passo, formato = CONTROLES[campo]
            ficha[campo] = colunas[n % 2].slider(
                rotulo, minimo, maximo, step=passo, format=formato, key=chave(campo),
                help=DESCRICOES[campo],
                **inicio(campo, converter=lambda v: float(min(max(v, minimo), maximo))))
    c1, c2 = st.columns(2, gap="medium")
    ficha["key"] = c1.selectbox("Tonalidade", range(12), format_func=lambda k: TONS[k],
                                key=chave("key"), **inicio("key", "index"))
    ficha["time_signature"] = c2.selectbox(
        "Compasso", compassos, format_func=lambda t: f"{t}/4", key=chave("time_signature"),
        **inicio("time_signature", "index", compassos.index))
    ficha["mode"] = int(c1.toggle("Modo maior", key=chave("mode"), **inicio("mode", converter=bool)))
    ficha["explicit"] = int(c2.toggle("Conteúdo explícito", key=chave("explicit"),
                                      **inicio("explicit", converter=bool)))
    return ficha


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
@st.cache_resource(show_spinner="Preparando os dados (só na primeira vez)...")
def dados_explorar():
    """Dataset limpo, índices do teste (mesma divisão do treino) e som padronizado."""
    if not DADOS_LIMPOS.exists():  # ex.: servidor recém-criado, só com o repositório
        preparar.main()
    dados = carregar_dados()
    _, teste = divisao_principal(dados)
    return dados, dados.index[teste], padronizar_som(dados)


def rotulo_musica(dados, i):
    linha = dados.loc[i]
    return (f"{linha['artists'].replace(';', ', ')} — {linha['track_name']} "
            f"({linha['track_genre']} · real {int(linha[ALVO])})")


def escolher_musica(dados, teste):
    """Busca por nome/artista entre as músicas do teste, ou sorteio."""
    c1, c2, c3 = st.columns([5, 6, 2], vertical_alignment="bottom")
    busca = c1.text_input("Buscar por música ou artista", icon=":material/search:",
                          placeholder="Frank Ocean, Rammstein, Anitta",
                          # Busca nova descarta o sorteio, que senão ficaria na frente dos achados.
                          on_change=lambda: st.session_state.pop("explorar_sorteio", None),
                          help="Só músicas do conjunto de teste, que o modelo não viu no treino.")
    if c3.button("Sortear", icon=":material/shuffle:", width="stretch"):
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
    return c2.selectbox("Música", opcoes, index=indice,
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
    # "Desfazer" troca a versão das chaves: os controles renascem nos valores reais.
    versao = st.session_state.get("versao_e_se", 0)

    def chave(campo):
        return f"x_{campo}_{i}_{versao}"

    nova = dict(ficha)
    nova["track_genre"] = st.selectbox("Gênero", generos, index=generos.index(ficha["track_genre"]),
                                       key=chave("genero"))
    for campo, valor in desenhar_controles(artefato, chave, ficha).items():
        if campo in CONTROLES:
            # Só conta como mudança se o controle se afastou do valor real
            # (valores fora da faixa do controle aparecem no limite dele).
            _, minimo, maximo, passo, _ = CONTROLES[campo]
            inicial = float(min(max(ficha[campo], minimo), maximo))
            valor = ficha[campo] if abs(valor - inicial) < passo / 2 else float(valor)
        nova[campo] = valor
    return nova


def desfazer_e_se():
    st.session_state.versao_e_se = st.session_state.get("versao_e_se", 0) + 1


def resultado_e_se(i, ficha, nova, resultado, artefato):
    """Coluna ao lado dos controles: nova previsão, mudanças e explicação."""
    if nova == ficha:
        vazio("Nenhuma mudança ainda",
              "Mexa em um controle ou troque o gênero: a nova previsão aparece aqui.")
        return
    try:
        modificado = prever(validar_ficha(nova, artefato), artefato)
    except ValueError as erro:
        st.error(str(erro))
        return
    comparacao = comparar_resultados(resultado, modificado)
    previsto = resultado["previsao"]["popularidade_prevista"]
    novo = modificado["previsao"]["popularidade_prevista"]
    painel("Nova previsão", f"Antes: {br(previsto)}",
           [("prevista", "Com as mudanças", novo, 1, f"{br(novo - previsto, 1, True)} pontos"),
            marca_genero(modificado)], compacto=True)
    lista_mudancas(comparacao["mudancas_feitas"])
    chave = (i, tuple(sorted(nova.items())))
    explicacoes = st.session_state.setdefault("explorar_e_se", {})
    with st.container(horizontal=True):
        explicar = chave not in explicacoes and st.button(
            "Explicar a mudança", icon=":material/auto_awesome:", type="primary")
        st.button("Desfazer tudo", icon=":material/undo:", on_click=desfazer_e_se)
    if explicar:
        texto = chamar_llm(processar.montar_mensagens_comparacao(comparacao))
        if texto is not None:
            explicacoes[chave] = texto
            st.rerun()  # redesenha sem o botão
    if chave in explicacoes:
        st.chat_message("assistant", avatar=AVATARES["assistant"]).markdown(explicacoes[chave])


def mostrar_vizinhas(dados, z, i, real):
    vizinhas = vizinhos_sonoros(dados, z, i, k=8)
    pops = vizinhas[ALVO]
    secao("Músicas que soam como esta",
          f"As 8 músicas do mesmo gênero com som mais parecido têm popularidade de {pops.min()} "
          f"a {pops.max()} (mediana {br(pops.median(), 0)}); esta tem {real}. "
          "Som parecido não garante popularidade parecida.")
    tabela = vizinhas.assign(artists=vizinhas["artists"].str.replace(";", ", "))
    st.dataframe(
        tabela.style.format(lambda v: br(v, 2), subset=["distancia"]),
        hide_index=True, width="stretch",
        column_order=["track_name", "artists", "album_name", ALVO, "distancia"],
        column_config={
            "track_name": "Música", "artists": "Artista", "album_name": "Álbum",
            ALVO: st.column_config.ProgressColumn("Popularidade", min_value=0, max_value=100,
                                                  format="%d"),
            "distancia": st.column_config.NumberColumn(
                "Distância sonora", help="Quanto menor, mais parecido o som.")})


def aba_explorar(artefato):
    dados, teste, z = dados_explorar()
    i = escolher_musica(dados, teste)
    if i is None:
        return
    linha = dados.loc[i]
    ficha, preenchidos, resultado = resultado_da_musica(dados, i, artefato)
    real, previsto = int(linha[ALVO]), resultado["previsao"]["popularidade_prevista"]
    erro = previsto - real

    painel(str(linha["track_name"]),
           f"{linha['artists'].replace(';', ', ')} · {linha['album_name']} · {linha['track_genre']}",
           [("real", "Popularidade real", real, 0, "no Spotify, de 0 a 100"),
            ("prevista", "Prevista pelo modelo", previsto, 1,
             f"{br(abs(erro))} pontos {'acima' if erro > 0 else 'abaixo'} da real"),
            marca_genero(resultado)],
           faixa=resultado["previsao"]["intervalo_da_previsao"])

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        mostrar_shap(resultado)
        if preenchidos:
            st.caption("Valor inválido no dataset, preenchido com o típico do gênero: "
                       + ", ".join(NOMES[c] for c in preenchidos))
    with c2:
        grupo("Explicação com IA")
        relatos = st.session_state.setdefault("explorar_relatos", {})
        if i not in relatos:
            st.caption("O modelo vê só o gênero e o som, nunca o artista. A LLM lê o resultado "
                       "e explica em texto por que a previsão ficou nesse valor.")
            if st.button("Explicar esta previsão", icon=":material/auto_awesome:",
                         type="primary", key=f"rel_{i}"):
                texto = chamar_llm(processar.montar_mensagens_relato(resultado))
                if texto is not None:
                    relatos[i] = texto
                    st.rerun()  # redesenha sem o botão
        else:
            st.markdown(relatos[i])

    secao("E se…?", "Os controles começam com os valores reais da música. Mude o som ou o "
                    "gênero e veja como o modelo reage.")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        nova = simulador_e_se(i, ficha, artefato)
    with c2, st.container(key="lado_e_se"):
        resultado_e_se(i, ficha, nova, resultado, artefato)

    mostrar_vizinhas(dados, z, i, real)


# ------------------------------------------------------------------ páginas
def aba_formulario(artefato):
    generos = artefato["categorias"]["track_genre"]
    tipicos = artefato["contexto_treino"]["valores_tipicos_por_genero"]
    secao("Monte uma música", "Escolha o gênero: os controles vão para os valores típicos "
                              "(medianas) dele no treino. Depois ajuste o som.", primeira=True)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        genero = st.selectbox("Gênero", generos, index=generos.index("pop"))
        # Ao trocar de gênero, os controles voltam aos valores típicos dele.
        if st.session_state.get("genero_form") != genero:
            st.session_state.genero_form = genero
            for campo, (_, minimo, maximo, *_) in CONTROLES.items():
                st.session_state[f"f_{campo}"] = float(
                    min(max(tipicos[genero][campo], minimo), maximo))
            for campo in ["key", "time_signature"]:
                st.session_state[f"f_{campo}"] = tipicos[genero][campo]
            for campo in ["explicit", "mode"]:
                st.session_state[f"f_{campo}"] = bool(tipicos[genero][campo])
        ficha = {"track_genre": genero,
                 **desenhar_controles(artefato, lambda campo: f"f_{campo}")}
    with c2, st.container(key="lado_form"):
        if st.button("Prever popularidade", type="primary", width="stretch"):
            try:
                ficha = validar_ficha(ficha, artefato)
                st.session_state.resultado_form = prever(ficha, artefato)
                st.session_state.chat_form = None
            except ValueError as erro:
                st.error(str(erro))
        resultado = st.session_state.get("resultado_form")
        if resultado:
            mostrar_resultado(resultado)
        else:
            vazio("Sem previsão ainda", "Ajuste os controles e clique em Prever popularidade.")
    if not resultado:
        return

    secao("Explicação com IA", "Peça a explicação e depois converse sobre o resultado.")
    llm = cliente_llm()
    if llm is None:
        aviso_llm()
        return
    cliente, modelo = llm
    if st.session_state.get("chat_form") is None and st.button(
            "Explicar o resultado", icon=":material/auto_awesome:"):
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
        st.chat_message(m["role"], avatar=AVATARES[m["role"]]).markdown(m["content"])
    if pergunta := st.chat_input("Pergunte sobre esta previsão"):
        with st.spinner("Pensando..."):
            try:
                processar.responder_chat(cliente, modelo, mensagens, pergunta)
            except Exception as erro:
                st.error("Chamada não concluída: " + type(erro).__name__)
        st.rerun()


def aba_assistente(artefato):
    secao("Descreva a música com suas palavras",
          "A LLM converte a descrição em atributos, executa o modelo de ML (tool calling) "
          "e explica o resultado.", primeira=True)
    llm = cliente_llm()
    if llm is None:
        aviso_llm()
        return
    cliente, modelo = llm
    if "historico_assistente" not in st.session_state:
        st.session_state.historico_assistente = [
            {"role": "system", "content": processar.REGRA_ASSISTENTE}]
        st.session_state.turnos = []
    pedido = None
    if st.session_state.turnos:
        if st.button("Nova conversa", icon=":material/add_comment:"):
            del st.session_state["historico_assistente"]
            st.rerun()
    else:
        st.caption("Comece por um exemplo ou escreva o seu:")
        for exemplo in EXEMPLOS_ASSISTENTE:
            if st.button(exemplo, icon=":material/music_note:"):
                pedido = exemplo
    for turno in st.session_state.turnos:
        st.chat_message("user", avatar=AVATARES["user"]).markdown(turno["pedido"])
        with st.chat_message("assistant", avatar=AVATARES["assistant"]):
            if turno["resultado"]:
                mostrar_resultado(turno["resultado"])
            st.markdown(turno["resposta"])
    pedido = st.chat_input("Gênero, clima, ritmo, duração…") or pedido
    if pedido:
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
    t = avaliacao["teste"]
    secao(f"Modelo escolhido: {artefato['nome']}",
          f"{avaliacao['divisao']} · {avaliacao['validacao_cruzada']} · popularidade zero "
          f"{avaliacao['popularidade_zero']}.", primeira=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Erro médio (MAE)", f"{br(t['MAE'])} pontos", border=True)
    c2.metric("RMSE", f"{br(t['RMSE'])} pontos", border=True)
    c3.metric("R²", br(t["R2"], 3), border=True,
              help="Parte da variação da popularidade que o modelo explica (0 a 1).")
    if ARQUIVO_METRICAS.exists():
        metricas = json.loads(ARQUIVO_METRICAS.read_text(encoding="utf-8"))
        tabela = pd.DataFrame([
            {"Modelo": nome, "RMSE (validação cruzada)": m["cv_rmse"], "MAE": m["teste"]["MAE"],
             "MSE": m["teste"]["MSE"], "RMSE": m["teste"]["RMSE"], "R²": m["teste"]["R2"] + 0.0}
            for nome, m in metricas["modelos"].items()]).sort_values("RMSE (validação cruzada)")
        secao("Comparação dos modelos",
              "Do menor para o maior erro na validação cruzada (treino); as demais métricas são "
              "do conjunto de teste, com faixas nunca vistas no treino.")
        st.dataframe(
            tabela.style.format(lambda v: br(v + 1e-9, 2), subset=tabela.columns[1:-1])
            .format(lambda v: br(abs(v) if abs(v) < 5e-4 else v, 3), subset=["R²"])
            .apply(lambda l: ["background-color: #1d3a2b; font-weight: 600"
                              if l["Modelo"] == artefato["nome"] else ""] * len(l), axis=1),
            hide_index=True, width="stretch")
    secao("Figuras da análise")
    figuras = sorted(PASTA_FIGURAS.glob("*.png"))
    for aba, numeros in zip(st.tabs(list(FIGURAS)), FIGURAS.values()):
        with aba:
            colunas = st.columns(2, gap="large")
            escolhidas = [f for f in figuras if int(f.stem.split("_")[0]) in numeros]
            for n, figura in enumerate(escolhidas):
                colunas[n % 2].image(str(figura), width="stretch")


def main():
    aplicar_estilo()
    try:
        artefato = artefato_cacheado()
    except (FileNotFoundError, ValueError) as erro:
        st.error(str(erro))
        st.stop()
    llm = cliente_llm()
    fatos = [("Modelo", artefato["nome"]),
             ("Erro médio no teste", f"{br(artefato['avaliacao']['teste']['MAE'])} pontos"),
             ("LLM", llm[1].split("/")[-1] if llm else "não configurada")]
    if os.getenv("LLM_BASE_URL"):
        fatos.append(("Serviço", os.getenv("LLM_BASE_URL")))
    cabecalho("Previsão de popularidade no Spotify",
              "Machine learning e LLM sobre 114 gêneros. Projeto de CARCDSI, IFSP.", fatos)
    aba0, aba1, aba2, aba3 = st.tabs([
        ":material/library_music: Explorar músicas", ":material/tune: Formulário",
        ":material/chat: Assistente", ":material/monitoring: Sobre o modelo"])
    with aba0:
        aba_explorar(artefato)
    with aba1:
        aba_formulario(artefato)
    with aba2:
        aba_assistente(artefato)
    with aba3:
        aba_sobre(artefato)


main()
