# Artigo (modelo SBC)

| Arquivo | Conteúdo |
|---|---|
| `artigo.tex` | texto do artigo (português, com Resumo e Abstract) |
| `referencias.bib` | referências — **conferir autores, títulos e anos antes de entregar** |
| `figuras/` | cópias das figuras de `resultados/figuras/` e uma tela da interface |
| `sbc-template.sty` | estilo oficial do modelo da SBC (versão de dezembro de 2017) |
| `sbc.bst` | estilo das referências do modelo da SBC (citações no formato `[Autor Ano]`) |

O `sbc.bst` é o arquivo distribuído com o modelo da SBC. Esta cópia é idêntica
às de oito repositórios públicos independentes que usam o modelo, e o formato
das citações confere com o PDF oficial do modelo.

## Como compilar

**Overleaf:** crie um projeto em branco, envie o conteúdo desta pasta e
compile. O documento principal é `artigo.tex`.

**Local (TeX Live):**

```bash
latexmk -pdf artigo.tex
```

## Figuras

As figuras são geradas pelos scripts do projeto (`python -m src.dados.explorar`
e `python -m src.analise.analisar`) em `resultados/figuras/`. Se elas forem
regeneradas, copie de novo para `figuras/`.
