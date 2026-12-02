# Registro de decisões do projeto

Decisões técnicas e a justificativa de cada uma. Este arquivo serve de base
para a seção de Metodologia e de Discussão do artigo.

Os módulos citados ficam em `src/`: `dados/` (preparar, explorar),
`modelo/` (treinar, prever), `analise/` (analisar) e `llm/` (processar,
avaliar); a interface é o `app.py`, na raiz. Comandos no README.

## D1 · Duplicatas por `track_id` (preparar.py)

- **Fato:** o CSV tem 114.000 linhas, mas só 89.741 `track_id` únicos. A mesma
  faixa aparece em vários gêneros (16.299 faixas em mais de um gênero). Entre
  as linhas do mesmo `track_id`, só `track_genre` e `popularity` mudam; todos os
  atributos de áudio são idênticos.
- **Decisão:** manter **uma linha por `track_id`**. O gênero é sorteado entre os
  rótulos da faixa (semente 42) e a popularidade é a **maior** registrada (as
  diferenças vêm do momento da coleta; 720 faixas têm valores diferentes).
- **Por quê:** manter as cópias daria peso maior às músicas populares, que
  costumam estar em mais gêneros, e colocaria a mesma faixa no treino e no teste.

## D2 · Mesma música com `track_id` diferentes (preparar.py / treinar.py)

- **Fato:** 4.747 músicas (mesmo artista + nome) têm mais de um `track_id`
  (versão do álbum, single, coletânea, remaster...), com até 45 versões.
- **Decisão:** manter as versões (a popularidade delas é diferente de verdade),
  mas criar `musica_id` = artista + nome normalizados e usá-lo como **grupo** na
  divisão treino/teste e na validação cruzada (`GroupShuffleSplit` / `GroupKFold`).
- **Por quê:** sem isso, o modelo "decora" a música no treino e acerta a outra
  versão no teste, inflando as métricas (vazamento de dados).
- **Revisão (grupo_id):** uma auditoria depois do primeiro treino achou 119
  faixas do teste (0,7%) com **áudio idêntico** a faixas do treino, publicadas
  com outro título — "Left and Right (Feat. Jung Kook of BTS)" × "Left and
  Right", "Der Fluss" × "El río" — que `musica_id` não unia. Agora o grupo
  (`grupo_id`) une, por *union-find*, faixas com o mesmo `musica_id` **ou** os
  mesmos atributos de áudio: 81.206 músicas → 80.810 grupos (366 uniões; o maior
  grupo continua com 45 faixas da mesma música). Os pares encontrados também
  mostram ruído no alvo: a mesma gravação aparece com popularidade 75 e 1.

## D3 · Popularidade zero (preparar.py / treinar.py)

- **Fato:** no CSV original, 16.020 linhas (14,1%) têm `popularity = 0`; após D1
  restam 9.347 faixas (10,4%). O histograma mostra um pico isolado em 0, fora da
  forma do resto da distribuição (`resultados/figuras/01_distribuicao_popularidade.png`).
- **Evidências de que o zero é artefato da coleta, e não "música impopular":**
  - 2.881 dessas faixas têm outra versão da mesma música com popularidade > 0;
  - 6.185 (66%) são de artistas que têm outras faixas com popularidade > 0;
  - os zeros se concentram em poucos gêneros (jazz 74%, iranian 66%, romance
    61%, latin 61%, country 59%), enquanto 19 gêneros quase não têm zeros
    (`resultados/figuras/03_zeros_por_genero.png`);
  - os atributos de áudio médios das faixas com zero são parecidos com os das
    demais (`resultados/eda.json`, chave `media_atributos_zero_vs_demais`).
- **Decisão:** tratar `popularity = 0` como **alvo ausente** e treinar o modelo
  principal **sem essas faixas**. Como experimento de comparação, treinar
  também com os zeros (`python -m src.modelo.treinar --com-zeros`) e reportar ambos.

## D4 · Valores inválidos (preparar.py)

- `tempo = 0` (157 faixas) e `time_signature` 0 ou 1 (1.008 faixas) são
  estimativas inválidas da API → convertidos em ausentes e preenchidos dentro do
  pipeline (`SimpleImputer`: mediana / mais frequente), aprendendo os valores
  só no treino.

## D5 · Atributos

- Removidos: `Unnamed: 0`, `track_id`, `artists`, `album_name`, `track_name`
  (identificadores; o artista seria um atalho que não existe para uma música nova).
- `duration_ms` → `duracao_min` (mais fácil de ler na interface e na explicação).
- `explicit` → 0/1; `key`, `time_signature` e `track_genre` → one-hot.

## D6 · Seleção e avaliação dos modelos (treinar.py)

- Modelos comparados: os quatro da Atividade 2 (DummyRegressor, Ridge,
  Random Forest, HistGradientBoosting) + uma referência extra, **média do
  gênero**, para medir quanto os atributos de áudio acrescentam ao gênero.
- Hiperparâmetros ajustados com `GridSearchCV` (Ridge) e `RandomizedSearchCV`
  (Random Forest: 8 combinações; HistGradientBoosting: 15) usando
  **GroupKFold com 5 folds só no treino** e RMSE como critério.
- O melhor modelo é escolhido pelo **RMSE da validação cruzada**, não pelo teste;
  o teste (20%, nunca visto) só é usado para relatar MAE, MSE, RMSE e R².
- As previsões são limitadas a 0..100 antes de calcular as métricas.
- Importância dos atributos por **permutação** no teste (6.000 faixas, 5
  repetições), medida como aumento do RMSE; o gênero é permutado como um único
  atributo (e não coluna one-hot por coluna).
- Experimentos extras com os mesmos hiperparâmetros, cada um repetido em 5
  divisões 80/20: (a) incluindo a popularidade zero; (b) divisão aleatória em
  vez de agrupada, para medir o vazamento entre versões da mesma música;
  (c) divisão agrupada por artista principal, para simular artistas novos.
  Além disso, (d) o sorteio do gênero de D1 refeito com 3 outras sementes.

## D7 · Explicação e LLM (prever.py / processar.py / app.py)

- **SHAP** (`TreeExplainer`) explica cada previsão; as colunas one-hot são
  somadas de volta ao atributo original, e o programa confere que
  valor base + contribuições = previsão antes de gravar o resultado.
- A **LLM não calcula nada**: ela recebe o JSON produzido pelo modelo (relato e
  chat) ou pede ao programa que execute o modelo por *tool calling*
  (assistente). Isso segue o padrão das aulas: o programa executa e devolve; a
  LLM interpreta.
- No assistente, só o gênero é obrigatório; os atributos que a descrição não
  permite estimar recebem o **valor típico (mediana) do gênero no treino**, e o
  resultado informa quais campos foram estimados e quais foram preenchidos.
- O gênero é restrito por `enum` na definição da ferramenta (114 gêneros) e a
  ficha passa pela mesma validação explícita de `prever.py`.
- Modelo de LLM padrão: `nvidia/nemotron-3.5-bolt-e4b` (o `openai/gpt-oss-20b`
  usado nas aulas foi retirado do catálogo da NVIDIA). Nos testes, o
  `nemotron-3.5-lightning-30b-a3b` também funcionou, mas foi ~2,5× mais lento.
- O intervalo exibido é **previsão ± MAE do teste**; os prompts deixam claro
  que não é a faixa de popularidade do gênero (a LLM confundiu os dois nos
  primeiros testes).
- **Fatos prontos em vez de dedução.** Nos testes, a LLM errou coisas que o
  programa sabe calcular: disse que 47,4 era "inferior" a 46,7, que a
  tonalidade 5 era Ré (é Fá) e que −6,9 dB era "volume baixo" (é alto para o
  dataset). Correção: `prever.py` grava frases prontas de comparação
  (`"4.2 pontos acima da média (60.6)"`), nomes legíveis de tonalidade, modo e
  compasso, e as descrições dos atributos trazem a mediana do dataset. Regra
  geral adotada: **o programa calcula; a LLM só redige**.
- **Números arredondados e temperatura 0.** O JSON enviado à LLM leva os números
  com 1 casa (atributos de áudio com 3), e as chamadas usam temperatura 0.
- **Limpeza de LaTeX no código.** Mesmo instruído, o modelo escrevia `$\pm$`
  em boa parte das respostas; `limpar_texto()` converte para texto simples.

## Nota para a discussão (artigo) · R² esperado é baixo

- Nenhum atributo de áudio tem correlação de Spearman com a popularidade acima
  de |0,20| (o maior é `instrumentalness`, −0,197).
- Só o gênero explica **R² ≈ 0,44** no dataset todo (0,43 no teste) ao prever a média do gênero; a maior
  parte do que dá para prever vem do gênero.
- A popularidade depende de fatores que **não estão no dataset**: artista,
  gravadora, marketing, playlists editoriais, data de lançamento, viralização.
- Portanto, um R² moderado não é falha de modelagem: é um limite do problema
  com estes dados, e deve ser discutido como tal.

## Resultados finais (treinar.py, execução completa)

Teste: 16.095 faixas; treino: 64.298 (divisão por `grupo_id`, semente 42).
Tempo total: ~18 min em 4 núcleos.

| Modelo | RMSE CV | MAE | MSE | RMSE | R² | Hiperparâmetros escolhidos |
|---|---:|---:|---:|---:|---:|---|
| Dummy (média) | 18,13 | 15,21 | 332,3 | 18,23 | 0,000 | — |
| Média do gênero | 13,60 | 9,82 | 188,7 | 13,74 | 0,432 | — |
| Ridge | 13,52 | 9,76 | 186,6 | 13,66 | 0,439 | α = 1 |
| Random Forest | 13,98 | 10,41 | 198,2 | 14,08 | 0,404 | max_depth 30, min_samples_leaf 10, max_features 0,33 |
| **HistGradientBoosting** | **13,18** | **9,24** | **176,0** | **13,27** | **0,470** | learning_rate 0,03, max_iter 600, max_leaf_nodes 63, min_samples_leaf 20, l2 1,0 |

Leituras para a discussão:

1. **Ranking igual na validação cruzada e no teste.** A escolha pelo RMSE da
   validação cruzada coincide com o melhor no teste.
2. **Random Forest ficou abaixo do Ridge.** Com 114 colunas one-hot de gênero,
   a floresta sorteia poucas colunas de gênero por divisão e aprende pior o
   efeito do gênero; o boosting, que corrige erros em sequência, aproveita melhor.
3. **Ganho do áudio sobre o gênero é pequeno:** R² 0,432 → 0,470 (+0,038);
   MAE 9,82 → 9,24.
4. **Importância por permutação** (aumento do RMSE, pontos): gênero 6,89;
   instrumentalness 0,40; energy 0,21; loudness 0,15; duração 0,15;
   acousticness 0,13; demais ≤ 0,11; key, mode e time_signature ≈ 0.
5. **Viés por faixa de popularidade real** (previsto − real): 1–20: +11,4;
   21–40: +4,7; 41–60: −5,6; 61–80: −16,8; 81–100: −33,4. O modelo encolhe as
   previsões em direção à média; não identifica hits.

### Experimentos repetidos em 5 divisões (sementes 42, 1, 2, 3, 4)

Com uma divisão só, trocar as músicas do teste move o R² em ~0,01 — o mesmo
tamanho das diferenças comparadas (o R² da divisão principal passou de 0,460
para 0,470 só porque o reagrupamento de D2 mudou as músicas do teste). Por
isso, cada cenário foi repetido nas mesmas 5 divisões, com os hiperparâmetros
escolhidos, e as diferenças foram calculadas par a par.

| Cenário (HistGradientBoosting) | R² (média ± desvio) | MAE |
|---|---:|---:|
| **Agrupado por música, sem zeros (protocolo)** | **0,471 ± 0,005** | 9,26 |
| Agrupado por música, com zeros | 0,350 ± 0,006 | 11,76 |
| Divisão aleatória, sem zeros | 0,488 ± 0,007 | 9,17 |
| Agrupado por artista principal, sem zeros | 0,453 ± 0,015 | 9,43 |

- **Zeros:** incluir a popularidade zero derruba o R² em 0,12 e aumenta o MAE em
  2,5 pontos — o modelo passa a tentar prever um artefato da coleta (D3).
- **Vazamento:** a divisão aleatória infla o R² em **+0,016 ± 0,007**, para cima
  em **5 de 5** divisões (≈ 1.300 faixas do teste têm a mesma música no treino).
  Diferença pequena, mas sistemática: é otimismo, não melhora real.
- **Artista novo:** quando nenhum artista do teste aparece no treino, o R² cai
  **0,018 ± 0,018** (mais baixo em 4 de 5 divisões). No protocolo principal,
  89% das faixas do teste são de artistas vistos no treino. O efeito é pequeno:
  o modelo não depende muito de "reconhecer" o som do artista, coerente com o
  gênero dominar a importância.
- **Sorteio do gênero** (D1, sementes 1, 2 e 3 em vez de 42): R² 0,476 ± 0,006,
  MAE 9,22–9,24. A escolha do gênero para faixas em vários gêneros não muda as
  conclusões.

## Avaliação da LLM (avaliar.py)

`src/llm/avaliar.py` gera relatos com a LLM (`nvidia/nemotron-3.5-bolt-e4b`) e
confere automaticamente se cada número citado existe no JSON enviado a ela
(aceitando arredondamento e as diferenças previsão − médias). Rodada final:
30 relatos por configuração, alternando cinco músicas (pop da `exemplos/ficha.json` e
fichas típicas de samba, metal, classical e k-pop) — `resultados/avaliacao_llm.json`.

| Configuração | Número fora do JSON | Resposta com LaTeX | Tempo médio |
|---|---:|---:|---:|
| prompt original (JSON completo, temperatura padrão, sem limpeza) | 0/30 | 0/30 | 2,8 s |
| prompt revisado (JSON completo, temperatura padrão, sem limpeza) | 0/30 | 0/30 | 3,0 s |
| **final** (prompt revisado + números arredondados + temperatura 0 + limpeza) | **0/30** | **0/30** | 2,9 s |

Leitura honesta dos resultados:

- Nesta rodada final, **nenhuma configuração citou número inexistente nem usou
  LaTeX**. As falhas vistas durante o desenvolvimento foram **intermitentes**:
  erros de cópia (ex.: "65,8" para uma previsão de 64,8) em 3 de 8 respostas
  num teste inicial; LaTeX sem a limpeza em 6 de 30 e 8 de 12 respostas em
  rodadas anteriores. As salvaguardas (arredondar, temperatura 0, instrução
  explícita, `limpar_texto()`) são baratas e foram mantidas, mas esta avaliação
  **não mostra diferença** entre as configurações.
- O verificador aceita arredondamento, por isso **não detecta arredondamento
  excessivo**: numa versão intermediária, o JSON levava o R² com 1 casa e a LLM
  escreveu "R² de 0,5" (o real é 0,470). O erro foi achado olhando a interface,
  e corrigido mantendo 3 casas nas métricas.
- O verificador só confere números. Os **erros de raciocínio**
  ("47,4 é inferior a 46,7", "tonalidade 5 = Ré") foram tratados por
  construção — o programa entrega as comparações e os nomes prontos — e
  conferidos manualmente no terminal e na interface.
- Limitações: uma única LLM e um único tipo de pergunta (o relato inicial); as
  respostas do chat e do assistente foram verificadas só manualmente.

## D8 · Fatores da popularidade (analisar.py)

Análises para responder "o que faz uma música ser popular?" e "até onde dá
para prever?", usando só o dataset e o modelo salvo. Resultados em
`resultados/analise.json` e figuras 10–13.

### Camadas: gênero × som × artista (5 divisões)

- **Método.** Nas mesmas 5 divisões agrupadas dos experimentos de D6:
  (1) média do gênero; (2) o modelo do sistema (gênero + som);
  (3) média do gênero + desvio do artista; (4) o mesmo HistGradientBoosting
  com o desvio do artista como atributo extra.
- **Desvio do artista:** média de (popularidade − média do gênero) das faixas
  do artista principal **no treino**, encolhida por n/(n+5) (artista com
  poucas faixas pesa menos); artista sem faixas no treino recebe 0. Para as
  linhas do próprio treino, o desvio é calculado fora da dobra (GroupKFold),
  para o modelo não aprender com o próprio alvo.
- **O artista entra só nesta análise.** O sistema continua prevendo por gênero
  e som, como declarado na Atividade 2.

| Camada | R² | MAE | R² intra-gênero | R² artista visto no treino | R² artista novo |
|---|---:|---:|---:|---:|---:|
| gênero | 0,435 ± 0,005 | 9,81 | 0 | 0,442 | 0,373 |
| gênero + som | 0,471 ± 0,005 | 9,26 | 0,064 | 0,478 | 0,409 |
| gênero + artista | 0,575 ± 0,009 | 7,96 | 0,248 | 0,597 | 0,373 |
| gênero + som + artista | 0,602 ± 0,010 | 7,38 | 0,295 | 0,619 | 0,443 |

- 89% das faixas do teste são de artistas presentes no treino.
- Leitura: **o artista acrescenta ~4× mais que o som** (+0,14 × +0,036).
- Observação para a discussão (hipótese): para artistas novos, o modelo com
  artista prevê melhor (0,443) que o modelo só de som (0,409), embora o
  desvio deles seja 0. Uma explicação plausível é que, ao "descontar" o
  artista no treino, o modelo atribui ao som só o que é do som.

### Perfil dos 114 gêneros (tipologia)

- R² intra-gênero do som e do artista calculado por gênero, juntando as
  previsões de teste das 5 divisões.
- Regra: **plano** se o desvio-padrão da popularidade no gênero < 6 pontos;
  **de artista** se o R² do artista ≥ R² do som + 0,10; **de som** se o R² do
  som ≥ o do artista; **misto** no resto. Os limites (6 e 0,10) são escolhas
  descritivas, não resultado de teste estatístico.
- Resultado: 79 de artista, 15 mistos, 12 planos, 8 de som. Medianas por
  gênero: som 0,024, artista 0,209. O som piora a previsão (R² intra < 0) em
  46 gêneros; o artista, em 5.
- Os **seis gêneros brasileiros** (brazil, forró, MPB, pagode, samba,
  sertanejo) são todos "planos" (desvio de 3,6 a 4,8 pontos): nesta amostra,
  quase todas as faixas deles têm popularidade parecida (~39–48), então nem
  som nem artista têm muito o que explicar. É uma característica da coleta,
  não uma conclusão sobre a música brasileira.

### Contrafactual: mexer no som × mexer no gênero

- 2.000 músicas sorteadas do teste, modelo do sistema.
- **Som:** o som da música (todos os atributos menos o gênero) é trocado pelo
  de 200 músicas reais do treino do mesmo gênero — mudanças realistas, não
  valores inventados. **Gênero vizinho:** os 5 gêneros cujo som médio é mais
  próximo do som da música. **Qualquer gênero:** os 114.
- Amplitude da previsão (máx − mín), mediana: som 18 pontos; gênero vizinho
  26; qualquer gênero 53. Ganho máximo (mediana): som +8,3; gênero vizinho
  +11,3; qualquer gênero +23,2. Em 56% das músicas, o melhor gênero vizinho
  rende mais que a melhor troca de som.
- Cada atributo sozinho, do percentil 10 ao 90 do gênero: de 0,9 (tempo) a
  2,3 pontos (loudness, energy).
- **Limite:** mede como **o modelo** reage, não um efeito causal no mundo real
  (mudar o gênero de uma música não é algo que se faz na prática).

### Gêmeos sonoros

- Distância euclidiana nos 10 atributos contínuos de som padronizados, dentro
  do mesmo gênero, excluindo versões da mesma música (grupo_id).
- Diferença de popularidade (mediana): vizinho sonoro de qualquer artista 5;
  vizinho de **outro** artista 6; faixa sorteada do mesmo gênero 7.
- Prever a popularidade pela média dos 5 vizinhos sonoros de outros artistas
  é pior que a média do gênero (R² intra = −0,14).
- Em 10,6% dos pares mais parecidos (10% menores distâncias), a diferença de
  popularidade é de 30 pontos ou mais.
- Exemplos (só a versão mais popular de cada música, popularidade ≥ 10, nomes
  diferentes): Rammstein "Radio" 70 × Area 11 "Tokyo House Party" 28;
  Indila "Dernière danse" 76 × Zed Yun Pavarotti "Mon frère" 33;
  Röyksopp "Eple" 55 × Groove Armada "Don't Give Up" 13.

### Aba "Explorar músicas" (app.py)

- Usa só as 16.095 músicas do teste (mesma `divisao_principal` do treino),
  para que a comparação real × prevista seja honesta.
- O "e se?" só registra como mudança o que o usuário alterou (valores fora da
  faixa de um controle não viram mudança falsa).
- A LLM explica a previsão e o erro (`anexar_musica_real`) e a mudança
  (`comparar_resultados`) a partir de fatos calculados pelo programa, como em D7.
