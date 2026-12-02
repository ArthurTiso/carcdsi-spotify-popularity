# Artigo (modelo SBC)

| Arquivo | Conteúdo |
|---|---|
| `artigo.tex` | texto do artigo (português, com Resumo e Abstract) |
| `referencias.bib` | referências — **conferir autores, títulos e anos antes de entregar** |
| `figuras/` | cópias das figuras de `resultados/figuras/` e uma tela da interface |

## Arquivos do modelo da SBC (necessários para compilar)

O `artigo.tex` usa `\usepackage{sbc-template}` e `\bibliographystyle{sbc}`.
Coloque nesta pasta os dois arquivos oficiais do modelo da SBC:

- `sbc-template.sty`
- `sbc.bst`

Eles vêm no modelo **SBC Conferences Template** do Overleaf
(*Open as Template* → *Menu* → *Download* → *Source*).

## Como compilar

**Overleaf:** crie um projeto em branco, envie o conteúdo desta pasta (com os
dois arquivos acima) e compile. O documento principal é `artigo.tex`.

**Local (TeX Live):**

```bash
latexmk -pdf artigo.tex
```

## Figuras

As figuras são geradas pelos scripts do projeto (`python -m src.dados.explorar`
e `python -m src.analise.analisar`) em `resultados/figuras/`. Se elas forem
regeneradas, copie de novo para `figuras/`.
