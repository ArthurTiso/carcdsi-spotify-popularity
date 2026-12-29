# Previsão de popularidade no Spotify com ML + LLM

**[Português](#português) · [English](#english)**

Projeto final da disciplina **CARCDSI** (IFSP). Sistema que estima a
popularidade (0–100) de uma música do Spotify a partir das características de
áudio e do gênero, explica cada previsão com **SHAP** e usa uma **LLM** (NVIDIA,
via SDK da OpenAI) para comunicar o resultado e para transformar uma descrição
em texto livre em uma previsão (*tool calling*).

| Aluno | Prontuário |
|---|---|
| Arthur de Morais Marques | CG3033856 |
| Vinícius Francisco Garcia Sobral | CG3034241 |

---

## Português

### Visão geral

```
dados/bruto/dataset.csv
   │  src/dados/preparar.py    limpeza, duplicatas, grupos da mesma música
   │  src/dados/explorar.py    análise exploratória (figuras 01–05)
   ▼
   │  src/modelo/treinar.py    5 modelos, validação cruzada agrupada (figuras 06–09)
   │  src/modelo/prever.py     ficha → previsão + SHAP
   ▼
   ├─► src/analise/analisar.py  fatores da popularidade (figuras 10–13)
   ├─► src/llm/processar.py     LLM explica, conversa e chama o modelo (tool calling)
   └─► app.py                   interface Streamlit
```

| Módulo | O que faz | Gera |
|---|---|---|
| `src/dados/preparar.py` | limpeza: duplicatas, valores inválidos, agrupamento de versões da mesma música, marcação da popularidade zero | `dados/processado/spotify_limpo.csv`, `resultados/preparacao.json` |
| `src/dados/explorar.py` | análise exploratória | `resultados/figuras/01..05_*.png`, `resultados/eda.json` |
| `src/modelo/treinar.py` | Dummy, média do gênero, Ridge, Random Forest e HistGradientBoosting; ajuste por validação cruzada agrupada (5 folds); métricas; importância por permutação; experimentos | `modelos/modelo.joblib`, `resultados/metricas.json`, `resultados/figuras/06..09_*.png` |
| `src/modelo/prever.py` | lê uma ficha (`exemplos/ficha.json`), valida, prevê e explica com SHAP | `exemplos/resultado.json` |
| `src/analise/analisar.py` | análises do artigo: quanto explicam gênero, som e artista; perfil dos 114 gêneros; contrafactual; gêmeos sonoros | `resultados/analise.json`, `resultados/figuras/10..13_*.png` |
| `src/llm/processar.py` | LLM: relato, chat e assistente com *tool calling* | — |
| `src/llm/avaliar.py` | mede se a LLM cita só números que existem no resultado | `resultados/avaliacao_llm.json` |
| `src/verificar.py` | confere instalação, dados, modelo, previsão e (com `--llm`) a chave | — |
| `src/config.py`, `src/graficos.py` | caminhos, colunas, semente; estilo das figuras | — |
| `app.py` | interface: explorar músicas reais (real × previsto, "e se?", músicas que soam parecido), formulário e assistente | — |

Decisões de metodologia (com justificativa e números) estão em
[`docs/decisoes.md`](docs/decisoes.md); a descrição de cada coluna, original
ou criada, está em [`docs/dicionario_dados.md`](docs/dicionario_dados.md).

### Resultados

Conjunto de teste: **16.095 faixas** (20%) de músicas que não aparecem no
treino (nem em outra versão, nem com áudio idêntico sob outro título).
Hiperparâmetros escolhidos por validação cruzada agrupada (5 folds).

| Modelo | RMSE (val. cruzada) | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Dummy (sempre a média) | 18,13 | 15,21 | 332,3 | 18,23 | 0,000 |
| Média do gênero | 13,60 | 9,82 | 188,7 | 13,74 | 0,432 |
| Ridge (α = 1) | 13,52 | 9,76 | 186,6 | 13,66 | 0,439 |
| Random Forest | 13,98 | 10,41 | 198,2 | 14,08 | 0,404 |
| **HistGradientBoosting** | **13,18** | **9,24** | **176,0** | **13,27** | **0,470** |

- O **HistGradientBoosting** foi o melhor: erra em média **9,2 pontos** de
  popularidade (o Dummy erra 15,2). Em 5 divisões diferentes, R² = 0,471 ± 0,005.
- **O gênero domina.** Sozinho, ele já explica R² = 0,43; os atributos de áudio
  acrescentam cerca de 0,04. Na importância por permutação, embaralhar o
  gênero aumenta o RMSE em 6,9 pontos; o segundo atributo (`instrumentalness`)
  aumenta só 0,4.
- **O modelo puxa as previsões para a média:** superestima faixas pouco
  populares (+11,4 pontos na faixa 1–20) e subestima hits (−33,4 na faixa
  81–100). Ele não serve para "descobrir hits".
- **Experimentos** (mesmos hiperparâmetros, 5 divisões cada): incluir a
  popularidade zero derruba o R² para 0,350; a divisão aleatória o infla em
  +0,016 (em 5 de 5 divisões), por vazamento entre versões da mesma música;
  testar só com artistas que não estão no treino reduz o R² em 0,018. Refazer
  o sorteio do gênero não muda os resultados.
- **Fidelidade da LLM:** em 90 explicações geradas para cinco músicas
  (`src/llm/avaliar.py`), nenhuma citou número que não estivesse no resultado do
  modelo. Erros vistos durante o desenvolvimento ("47,4 é inferior a 46,7",
  tonalidade errada, LaTeX no texto) eram intermitentes e foram tratados por
  construção: comparações e nomes são calculados pelo programa, não pela LLM.

#### Fatores da popularidade (`src/analise/analisar.py`)

**Quanto cada fator explica** (média de 5 divisões; o artista entra só nesta
análise, não no sistema):

| Previsão a partir de | R² | MAE | Explica da variação dentro do gênero |
|---|---:|---:|---:|
| só a média do gênero | 0,435 | 9,81 | — |
| gênero + som (o sistema) | 0,471 | 9,26 | 6,4% |
| gênero + histórico do artista | 0,575 | 7,96 | 24,8% |
| gênero + som + artista | 0,602 | 7,38 | 29,5% |

- **Quem canta pesa ~4 vezes mais do que como a música soa:** o artista
  acrescenta 0,14 de R²; o som, 0,04. Para artistas que não aparecem no
  treino (11% do teste) não há histórico, e o sistema (gênero + som) fica com
  R² 0,41.
- **Os gêneros são diferentes entre si:** em 79 dos 114, o artista explica
  bem mais do que o som; em 8 (clássica, sleep, edm…), o som explica mais; e
  12 são "planos", com popularidade quase constante — entre eles **os seis
  gêneros brasileiros** (brazil, forró, MPB, pagode, samba, sertanejo).
- **Contrafactual:** trocar o som de uma música pelo de músicas reais do mesmo
  gênero move a previsão em 18 pontos (mediana); trocar para um gênero
  sonoramente vizinho, 26; para qualquer gênero, 53. Um atributo sozinho
  (do p10 ao p90 do gênero) move só de 1 a 2,3 pontos.
- **Gêmeos sonoros:** a música mais parecida no som, de outro artista e do
  mesmo gênero, difere em 6 pontos de popularidade (mediana) — quase o mesmo
  que uma faixa sorteada do gênero (7). Ex.: "Radio", do Rammstein (70) ×
  "Tokyo House Party", do Area 11 (28); "Dernière danse", da Indila (76) ×
  "Mon frère", de Zed Yun Pavarotti (33).

A popularidade depende de fatores que não estão nos dados (artista, marketing,
playlists, data de lançamento); um R² moderado é um limite do problema, não
uma falha do modelo. Detalhes e justificativas em
[`docs/decisoes.md`](docs/decisoes.md).

#### Interface

| Música real: popularidade real × prevista e SHAP | "E se…?" com explicação da LLM |
|---|---|
| ![Lost, de Frank Ocean: real 85, prevista 67](docs/imagens/explorar_real_x_previsto.png) | ![Simulador e se](docs/imagens/explorar_e_se.png) |
| **Músicas que soam como esta** | **Assistente com *tool calling*** |
| ![Vizinhas sonoras](docs/imagens/explorar_vizinhas.png) | ![Assistente em texto livre](docs/imagens/interface_assistente.png) |

Figuras da análise e dos modelos: [`resultados/figuras/`](resultados/figuras/).

### Como executar

Requisitos: **Python 3.14** e uma chave da NVIDIA (build.nvidia.com) para a parte
de LLM. O dataset original já está em `dados/bruto/dataset.csv`. Todos os
comandos são executados **na raiz do projeto**.

**Windows (PowerShell)** — uma linha por vez:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.dados.preparar
.\.venv\Scripts\python.exe -m src.dados.explorar
.\.venv\Scripts\python.exe -m src.modelo.treinar
.\.venv\Scripts\python.exe -m src.analise.analisar
.\.venv\Scripts\python.exe -m src.modelo.prever
$env:NVIDIA_API_KEY = "nvapi-..."
.\.venv\Scripts\python.exe -m src.verificar --llm
.\.venv\Scripts\python.exe -m src.llm.processar --modo relato
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux / macOS:**

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.dados.preparar
.venv/bin/python -m src.dados.explorar
.venv/bin/python -m src.modelo.treinar
.venv/bin/python -m src.analise.analisar
.venv/bin/python -m src.modelo.prever
export NVIDIA_API_KEY="nvapi-..."
.venv/bin/python -m src.verificar --llm
.venv/bin/python -m src.llm.processar --modo relato
.venv/bin/python -m streamlit run app.py
```

**Atalho para só testar o app (sem treinar):** o modelo treinado está em
`modelos/modelo.joblib` e o app gera os dados limpos na primeira abertura; basta
instalar e abrir o app. As figuras e os resultados do artigo já estão
versionados em `resultados/`.

**App publicado:** <https://carcdsi-spotify-popularity.streamlit.app/> (Streamlit
Community Cloud, atualizado a cada envio para a `main`). A chave da LLM fica nos
*Secrets* do app, como `NVIDIA_API_KEY = "nvapi-..."`, nunca no repositório.

Observações:

- `src.modelo.treinar` leva cerca de 20 minutos em 4 núcleos (busca de
  hiperparâmetros e experimentos). Para testar o código mais rápido: `--rapido`.
  Para o experimento com a popularidade zero no modelo principal: `--com-zeros`.
- `src.analise.analisar` leva cerca de 3 minutos e precisa do modelo treinado.
  Para rodar só uma parte: `--parte camadas|generos|contrafactual|gemeos`.
- `src.llm.processar` tem três modos: `--modo relato` (explica
  `exemplos/resultado.json`), `--modo chat` (relato + conversa) e
  `--modo assistente` (descreva a música em texto; a LLM chama o modelo de ML).
- `src.modelo.prever` aceita outra ficha: `--ficha minha.json --saida saida.json`.
- Modelo de LLM padrão: `nvidia/nemotron-3.5-bolt-e4b`. Para trocar, defina
  `NVIDIA_MODEL` (ex.: `nvidia/nemotron-3.5-lightning-30b-a3b`). Para usar outro
  serviço compatível com a API da OpenAI, defina também `LLM_BASE_URL`.
- **Nunca** publique sua chave: ela fica só na variável de ambiente do terminal.

### Estrutura

```
├── app.py                   # interface (streamlit run app.py)
├── requirements.txt         # versões fixas (Python 3.14)
├── src/                     # código do sistema
│   ├── config.py            # caminhos, colunas, semente, origem do dataset
│   ├── graficos.py          # estilo comum das figuras
│   ├── verificar.py         # checagem da instalação
│   ├── dados/               # preparar.py, explorar.py
│   ├── modelo/              # treinar.py, prever.py
│   ├── analise/             # analisar.py
│   ├── llm/                 # processar.py, avaliar.py
│   └── interface/           # componentes.py (painel, SHAP), estilo.css
├── static/                  # fonte Figtree (licença OFL), servida pelo app
├── dados/
│   ├── bruto/dataset.csv    # original do Kaggle
│   └── processado/          # gerado pela preparação (não versionado)
├── modelos/modelo.joblib    # modelo treinado (gerado por treinar.py)
├── exemplos/                # ficha.json (entrada) e resultado.json (saída de prever)
├── resultados/              # métricas e análises (JSON) e figuras 01–13
├── artigo/                  # artigo no modelo da SBC (artigo.tex, referencias.bib, figuras, estilos da SBC)
├── docs/
│   ├── decisoes.md          # decisões de metodologia e resultados
│   ├── dicionario_dados.md  # colunas originais e criadas
│   └── imagens/             # telas da interface
└── .streamlit/config.toml   # aparência da interface
```

### Dados

Spotify Tracks Dataset, de Maharshi Pandya, disponível no
[Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
e no [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset):
114.000 linhas, 114 gêneros (1.000 faixas cada), atributos de áudio da API do
Spotify, coletados em 2022. Licença indicada no cartão do Hugging Face: BSD.
O CSV original está incluído para facilitar a replicação, com crédito ao autor.
Dicionário completo: [`docs/dicionario_dados.md`](docs/dicionario_dados.md).

---

## English

### Overview

Final project for the **CARCDSI** course (IFSP). The system estimates the
popularity (0–100) of a Spotify track from its audio features and genre,
explains every prediction with **SHAP**, and uses an **LLM** (NVIDIA, through
the OpenAI SDK) to communicate the result and to turn a free-text description
into a prediction (*tool calling*).

| Module | Purpose |
|---|---|
| `src/dados/preparar.py` | data cleaning (duplicates, invalid values, grouping versions of the same song, flagging zero popularity) |
| `src/dados/explorar.py` | exploratory data analysis (figures 01–05) |
| `src/modelo/treinar.py` | Dummy, genre-mean, Ridge, Random Forest and HistGradientBoosting; grouped 5-fold cross-validation; test metrics; permutation importance; extra experiments |
| `src/modelo/prever.py` | reads `exemplos/ficha.json`, validates it, predicts and explains with SHAP → `exemplos/resultado.json` |
| `src/analise/analisar.py` | article analyses: how much genre, sound and artist explain; profile of the 114 genres; counterfactual experiment; "sound twins" |
| `src/llm/processar.py` | LLM: report, chat and tool-calling assistant |
| `src/llm/avaliar.py` | measures whether the LLM only cites numbers present in the model output |
| `src/verificar.py` | checks installation, data, model, prediction and (with `--llm`) the API key |
| `app.py` | Streamlit interface: explore real songs (actual × predicted, "what if?", similar-sounding songs), form and assistant |

Methodology decisions are documented (in Portuguese) in
[`docs/decisoes.md`](docs/decisoes.md).

### Results

Test set: **16,095 tracks** (20%) from songs never seen in training (not as
another version, nor as identical audio under another title).
Hyperparameters chosen by grouped 5-fold cross-validation.

| Model | RMSE (CV) | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Dummy (always the mean) | 18.13 | 15.21 | 332.3 | 18.23 | 0.000 |
| Genre mean | 13.60 | 9.82 | 188.7 | 13.74 | 0.432 |
| Ridge (α = 1) | 13.52 | 9.76 | 186.6 | 13.66 | 0.439 |
| Random Forest | 13.98 | 10.41 | 198.2 | 14.08 | 0.404 |
| **HistGradientBoosting** | **13.18** | **9.24** | **176.0** | **13.27** | **0.470** |

- HistGradientBoosting is the best model: mean absolute error of **9.2
  popularity points** (Dummy: 15.2); R² = 0.471 ± 0.005 over 5 splits.
- **Genre dominates:** on its own it explains R² = 0.43; audio features add
  about 0.04.
- The model **shrinks predictions toward the mean**: +11.4 points for tracks
  with popularity 1–20 and −33.4 for hits (81–100).
- Experiments (5 splits each): including zero-popularity tracks lowers R² to
  0.350; a random split inflates it by +0.016 (5 of 5 splits) through leakage
  between versions of the same song; unseen artists lower it by 0.018.
- **LLM faithfulness:** across 90 explanations for five songs
  (`src/llm/avaliar.py`), the LLM never cited a number absent from the model
  output. Intermittent errors seen during development (wrong above/below
  comparisons, wrong key names, LaTeX) were fixed by design: comparisons and
  names are computed by the program, not by the LLM.

**Popularity factors (`src/analise/analisar.py`, 5 splits):** genre alone R² 0.435 →
+ sound (the system) 0.471 → + artist history 0.575 → all 0.602. Who performs
matters ~4× more than how the song sounds. In 79 of 114 genres the artist
explains far more than sound; 12 genres are "flat" (almost constant
popularity), including all six Brazilian ones. Swapping a song's sound for
real profiles of its genre moves the prediction by 18 points (median);
switching genre, 26–53. The most similar-sounding song by another artist
differs by 6 popularity points (median), about the same as a random song of
the genre (7).

### How to run

Requirements: **Python 3.14** and an NVIDIA API key (build.nvidia.com) for the
LLM features. The raw dataset is already in `dados/bruto/dataset.csv`. Run every
command from the project root.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.dados.preparar
.venv/bin/python -m src.dados.explorar
.venv/bin/python -m src.modelo.treinar      # ~20 min on 4 cores; --rapido for a quick test
.venv/bin/python -m src.analise.analisar    # ~3 min; factor analyses for the article
.venv/bin/python -m src.modelo.prever
export NVIDIA_API_KEY="nvapi-..."
.venv/bin/python -m src.verificar --llm
.venv/bin/python -m src.llm.processar --modo relato    # or: chat | assistente
.venv/bin/python -m streamlit run app.py
```

To only try the app, install and open it: the trained model is in
`modelos/modelo.joblib` and the app prepares the data on first launch. Online:
<https://carcdsi-spotify-popularity.streamlit.app/>.

On Windows, use `.\.venv\Scripts\python.exe` instead of `.venv/bin/python` and
`$env:NVIDIA_API_KEY = "nvapi-..."` to set the key.

### Data

Spotify Tracks Dataset by Maharshi Pandya,
[Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) /
[Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset)
(BSD license per the dataset card). The raw CSV is included, with credit to the
author. Column dictionary (Portuguese): [`docs/dicionario_dados.md`](docs/dicionario_dados.md).
