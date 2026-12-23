<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-pt-BR-dark.svg">
  <img src="assets/brand/banner-pt-BR-light.svg" width="100%" alt="O preço do isolamento: quando dividir um serviço em células compensa">
</picture>

<h3>Dividir um serviço em células pode conter um cliente defeituoso. O custo disso depende do roteador e de quão uniforme é o uso pelos clientes.</h3>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18641335.svg)](https://doi.org/10.5281/zenodo.18641335)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Content: CC BY 4.0](https://img.shields.io/badge/content-CC%20BY%204.0-lightgrey.svg)](LICENSES/CC-BY-4.0.txt)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-179%20passing-brightgreen.svg)](tests/)
[![Pre-registered](https://img.shields.io/badge/pre--registered-RFC%203161%20%2B%20OpenTimestamps-informational.svg)](data/PREREGISTRATION.md)
[![Seals](https://img.shields.io/badge/reproducible-SHA--256%20seals-informational.svg)](REPRODUCIBILITY.md)
[![CI](https://github.com/ulissesflores/mit507-yape-architecture-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/ulissesflores/mit507-yape-architecture-sim/actions/workflows/ci.yml)
[![REUSE status](https://api.reuse.software/badge/github.com/ulissesflores/mit507-yape-architecture-sim)](https://api.reuse.software/info/github.com/ulissesflores/mit507-yape-architecture-sim)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/ulissesflores/mit507-yape-architecture-sim/badge)](https://securityscorecards.dev/viewer/?uri=github.com/ulissesflores/mit507-yape-architecture-sim)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18550/badge)](https://www.bestpractices.dev/projects/18550)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ulissesflores/mit507-yape-architecture-sim/blob/main/colab/replication.ipynb)

[English](README.md) · **Português (Brasil)** · [Español](README.es.md) · [Italiano](README.it.md) · [עברית](README.he.md)

</div>

> [!IMPORTANT]
> **Achado.** Numa simulação com serviço exponencial, 60 células e 80% de carga, o shuffle sharding com
> escolha de duas manteve o percentil 99 do tempo no sistema perto do grupo único quando os clientes
> eram igualmente ativos: 5,3 contra 4,6 tempos médios de serviço. Com atividade desigual entre os
> clientes (expoente de popularidade 0,8), chegou a 178,0, e 7,9% das requisições estouraram o tempo
> e não entram nesse número. Duas hipóteses secundárias falharam e são relatadas abaixo.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-pt-BR-dark.svg">
  <img src="assets/brand/findings-pt-BR-light.svg" width="100%" alt="Três achados. Cauda, com 60 células, carga 0,8 e chaves uniformes: o percentil 99 do tempo no sistema é 4,6 para o grupo único, 12,0 para a divisão por requisição, 5,3 para o shuffle sharding com escolha de duas e 439,7 para a afinidade por chave. Regra de sinal: uma fórmula fixada antes das execuções previu qual roteador deixa menos clientes acima do orçamento em 21 de 21 configurações claras, todas na carga 0,8 com chaves uniformes. Shuffle sharding: menos clientes acima do orçamento que a afinidade por chave em 24 de 24 configurações com veneno raro, de 12 a 60 células e orçamentos de erro de 5% e 10%; com chaves uniformes, recupera de 91% a 98% da cauda perdida na divisão por requisição.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/verify-dark.gif">
  <img src="assets/demo/verify-light.gif" width="100%" alt="Gravação de terminal: o congelamento do pré-registro e os dois carimbos de tempo conferem, os arquivos publicados passam nas verificações SHA-256 e cada número impresso nas duas edições do artigo confere com as saídas">
</picture>

## Artigo

**O preço do isolamento: quando dividir um serviço em células compensa** (Codex Hash Research
Report 2026-13, versão 3.0.0).

| Edição | PDF | DOCX |
|---|---|---|
| **Português (Brasil)** | [**paper-final.pdf**](docs/paper/paper-final.pdf) | [docx](docs/paper/paper-final.docx) |
| English | [paper-final-en.pdf](docs/paper/paper-final-en.pdf) | [docx](docs/paper/paper-final-en.docx) |

Mesmo modelo, mesmas execuções e mesmos números nas duas edições; os READMEs em espanhol,
italiano e hebraico apontam para a edição inglesa.

## O que este trabalho acrescenta

1. **Uma só régua para os dois lados da troca.** Os guias de engenharia descrevem o que as células
   compram (um alcance de falha limitado) e a teoria de filas precifica o que elas custam
   (agrupamento perdido); aqui os dois são medidos com a mesma capacidade total, com a mesma
   métrica, roteador por roteador.
2. **Fórmulas fechadas que decidem antes dos dados.** Equações para o custo de cauda dos roteadores estáticos (divisão de Bernoulli, afinidade por chave, rodízio) e para a fração de clientes acima do orçamento de erro sob um cliente envenenado
   (Equações 1 a 9 do artigo), usadas para escolher as configurações do teste de sinal e prever
   o sinal de cada uma só a partir dos parâmetros; a regra de sinal valeu em 21 de 21 configurações claras, todas na carga 0,8
   com chaves uniformes, incluindo uma inversão quando o orçamento muda.
3. **Um simulador exato, validado e pré-registrado.** 19 linhas de resposta conhecida contra as
   fórmulas fechadas, mutantes e defeitos plantados que precisam ser pegos, um plano de análise
   congelado e carimbado, e cada número impresso conferido por um teste contra as saídas.

## Em resumo

| Item | Valor |
|---|---|
| Serviço | 120 servidores idênticos divididos em *N* ∈ {1, 2, 4, 6, 12, 30, 60} células; chegadas de Poisson; serviço exponencial e lognormal |
| Clientes | 1.000 chaves com popularidade Zipf, expoente 0, 0,8 ou 1,1 |
| Roteadores | divisão aleatória (Bernoulli) por requisição, a mesma entre células vivas (verificação de saúde), round robin, afinidade por chave, shuffle sharding com escolha de duas, shuffle sharding sem verificação de saúde |
| Quedas | uma célula morre com tudo o que há nela, fica fora por 20 tempos médios de serviço e volta vazia; quedas independentes ou um cliente envenenado cujas requisições defeituosas derrubam a célula em que caem |
| Métricas | percentil 99 do tempo no sistema; fração de falhas; fração de clientes cuja fração de falhas passa de um orçamento de erro *b* ∈ {0,001, 0,01, 0,05, 0,1} |
| Grade | 18.900 execuções sem quedas e 15.120 com quedas; 30 réplicas por configuração, números aleatórios comuns |
| Inferência | pareada por réplica; Bonferroni dentro de cada família de hipóteses |
| Pré-registro | congelado e carimbado (RFC 3161 e OpenTimestamps) em 2026-12-22, antes da primeira execução confirmatória |

## Início rápido

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python run_all.py              # Track 1: a few minutes
```

Saída esperada (últimas linhas):

```text
== analysis
H1 PASS
H2 PASS
H3 PASS
H4 FAIL
H5 PASS
H6 PASS
H3c PASS | H5d FAIL
re-analysis equals output/results.json (floats to 1e-9 relative)
...
24 vector figures byte-identical

ALL CHECKS PASSED
```

`H4 FAIL` e `H5d FAIL` são resultados, não erros: duas hipóteses secundárias que falharam e são
relatadas no artigo. `python run_all.py --full` também reexecuta as duas grades a partir das
sementes registradas (cerca de 20 minutos em 14 núcleos) e exige os mesmos arquivos. Alternativa
sem instalação: o
[notebook no Colab](https://colab.research.google.com/github/ulissesflores/mit507-yape-architecture-sim/blob/main/colab/replication.ipynb).
O que cada selo prova e com que precisão: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Resultados

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/fig3-cost-pt-dark.png">
  <img src="output/figures/fig3-cost-pt.png" width="100%" alt="Percentil 99 do tempo no sistema contra o número de células, nas cargas 0,8 e 0,9, com chaves uniformes. O grupo único fica em 4,6. Com 30 e 60 células, a afinidade por chave fica em 324,8 e 439,7 na carga 0,8, e em 432,6 e 455,2 na carga 0,9. A divisão por requisição chega a 12,0 e 23,3 com 60 células, o round robin a 7,1 e 12,5, e o shuffle sharding com escolha de duas a 5,3 e 5,9.">
</picture>

| Hipótese | Papel | Resultado |
|---|---|---|
| H1 o simulador reproduz as fórmulas fechadas | portão | **passa**: 19 linhas, 5 mutantes, 10 transições, 5 defeitos plantados |
| H2 o round robin tem cauda menor que a divisão por requisição onde há fila | secundária | **passa**: 48 de 48 |
| H3 a Equação (9) prevê se diluir ou concentrar deixa menos clientes acima do orçamento | **primária** | **passa**: 21 de 21 configurações claras, entre 192 (em 164 a fórmula é indefinida), com uma inversão (+0,912 em *b* = 0,01, −0,088 em *b* = 0,1) |
| H3c a Equação (9) é calibrada | secundária | **passa**: 28 de 28, erro máximo 0,007 |
| H4 a fração de falhas sob quedas independentes segue a Equação (6) | secundária | **falha**: só 32 de 72 células dentro da margem (eram exigidos 90%); uma falha de precisão com *N* pequeno, não um viés |
| H5 o shuffle sharding com escolha de duas vence a afinidade por chave | **primária** | **passa**: (a) 24 de 24 com veneno raro, de 12 a 60 células e orçamentos de 5% e 10%, (b) com chaves uniformes, de 91% a 98% da cauda perdida na divisão por requisição, (c) fila estacionária em pelo menos 96% das execuções em que a afinidade era instável e havia divisão estável |
| H5d com veneno frequente, a escolha de duas perde para a afinidade | secundária | **falha**: 7 de 12 configurações foram no sentido oposto |
| H6 a verificação de saúde transforma um cliente envenenado em capacidade perdida (Equação 7) | **primária** | **passa**: 16 de 16 |

**Onde a escolha de duas se sustenta.** Percentil 99 do tempo no sistema, em tempos médios de serviço,
na carga 0,8 com serviço exponencial; entre parênteses, o intervalo de 95% da média de 30 execuções.
Os percentis cobrem só as requisições atendidas: a que passaria de 500 tempos médios de serviço conta
como tempo estourado.

| Popularidade das chaves | Células | Grupo único | Shuffle sharding, escolha de duas | Afinidade por chave | Tempo estourado: escolha de duas / afinidade |
|---|---|---|---|---|---|
| uniforme | 30 | 4,6 | 4,7 (4,7–4,7) | 324,8 (282,1–367,5) | 0,0% / 2,4% |
| uniforme | 60 | 4,6 | 5,3 (5,3–5,3) | 439,7 (430,5–448,9) | 0,0% / 9,0% |
| expoente 0,8 | 30 | 4,6 | 5,0 (4,9–5,1) | 400,8 (362,8–438,7) | 0,0% / 30,2% |
| expoente 0,8 | 60 | 4,6 | 178,0 (109,3–246,7) | 436,4 (424,9–448,0) | 7,9% / 36,3% |
| expoente 1,1 | 30 | 4,6 | 364,1 (308,3–419,9) | 311,3 (237,3–385,3) | 25,6% / 49,9% |
| expoente 1,1 | 60 | 4,6 | 229,2 (162,6–295,8) | 387,0 (347,7–426,3) | 35,9% / 56,6% |

**Até onde vai um cliente envenenado raro.** Fração de clientes acima do orçamento de erro, na carga
0,8 com chaves uniformes.

| Células | Orçamento de erro | Divisão por requisição | Shuffle sharding, escolha de duas | Afinidade por chave |
|---|---|---|---|---|
| 12 | 1% | 100,0% | 2,9% | 8,8% |
| 12 | 10% | 0,0% | 0,5% | 8,8% |
| 60 | 1% | 40,4% | 0,7% | 17,0% |
| 60 | 10% | 0,0% | 0,0% | 16,7% |

Com o grupo único, todos os clientes passam dos dois orçamentos. Com 12 células, a divisão por requisição
deixa todos acima do orçamento apertado e ninguém acima do folgado: essa é a inversão da H3. A afinidade por chave
atinge cerca de 1/*N* dos clientes com 12 células e muito mais com 60.
Com orçamento de 0,1%, a ordem se inverte com 12 células: 31,4% dos clientes acima dele com a escolha de duas, 8,8% com a afinidade por chave.

Vereditos completos: [`output/results.json`](output/results.json); figuras (SVG, PDF, PNG, inglês e
português): [`output/figures/`](output/figures/).

## O que se afirma e o que não se afirma

**Afirma-se.** Neste modelo, com capacidade igual e uma só métrica, o roteador decide se as células
compram isolamento e quanto custam em cauda; a Equação (9) prevê o sinal de "concentrar ou diluir"
só a partir dos parâmetros, onde está definida; o shuffle sharding com escolha de duas ficou perto
do grupo único na cauda com chaves uniformes; com veneno raro, nas cargas 0,8 e 0,9, expoente 0 ou 0,8,
de 12 a 60 células e orçamentos de erro de 5% e 10%, deixou menos clientes acima do orçamento que a afinidade por chave; enviar só para células vivas transforma um cliente envenenado frequente em capacidade
perdida, na utilização que a Equação (7) prevê.

**Não se afirma.** Isto é um modelo, não telemetria: não há novas tentativas, tempestades de
repetição nem estados metaestáveis, as quedas matam o trabalho em andamento e as células voltam
vazias. Só foram rodados 120 servidores, uma indisponibilidade de 20 unidades e duas classes de
queda. A confirmação de H3 vale na carga 0,8 com chaves uniformes: em 164 de 192 configurações a
fórmula de afinidade ficou indefinida porque a célula envenenada é instável em alguma réplica. Os
números de cauda estão em unidades de tempo médio de serviço, não em milissegundos de um sistema
real.

**Congelado.** O pré-registro, o código cujo hash ele registra, o ambiente travado, os registros de
validação e as execuções confirmatórias. Uma mudança na análise é uma nova versão com um novo
pré-registro.

## Integridade

```bash
python scripts/freeze_prereg.py --check-stamped   # frozen code and record; RFC 3161 and OpenTimestamps proofs
sha256sum -c SHA256SUMS                           # runs, analysis, post hoc table, printed numbers
```

O arquivo carimbado é `data/preregistration.sha256`: ele guarda o SHA-256 de
`data/PREREGISTRATION.md` (`0fd84c3f…6ccb98`, o valor impresso no artigo) e o de
`data/prereg-code.sha256`, a lista do código e dos registros congelados. A FreeTSA o carimbou em
2026-12-22 às 05:58:15 UTC (RFC 3161) e o OpenTimestamps o ancora no Bitcoin. A CI repete a Trilha 1
a cada push.

## Estrutura

```text
README*.md            this file in 5 languages
docs/paper/           the paper in PDF and DOCX, English and Portuguese
docs/adr/             architecture decision records
docs/community/       code of conduct in the other four languages
isolation/            simulator, closed forms, known-answer validation (frozen)
scripts/              grids, analysis, freeze check, figures, schematic, printed numbers
posthoc/              coverage table of H3, made after the data and labelled as such
data/                 pre-registration, frozen hashes, RFC 3161 and OpenTimestamps proofs
output/runs/          the two confirmatory grids and their manifests
output/               results.json, validation records, figures
runs/confirmatory/    run manifest with the exact environment
paper_numbers.json    every printed number, its source file and both printed forms
tests/                validation, planted defects, printed numbers
run_all.py            single entry point (Track 1; --full for Track 2)
colab/                zero-setup replication notebook
assets/               banner, finding cards, terminal recording, README copies of Figure 3
legacy/               version 2.0.0, unchanged
LICENSES/             full licence texts
```

## Autor

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lab-lockup-dark.png">
  <img src="assets/brand/lab-lockup-light.png" width="300" alt="Codex Hash Research Laboratory">
</picture>

**Carlos Ulisses Flores** — CTO e pesquisador-chefe, Codex Hash Research Laboratory.

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--6034--7765-a6ce39.svg)](https://orcid.org/0000-0002-6034-7765)
[![Website](https://img.shields.io/badge/web-ulissesflores.com-blue.svg)](https://ulissesflores.com)
[![Lattes](https://img.shields.io/badge/Lattes-6905246706890561-green.svg)](https://lattes.cnpq.br/6905246706890561)

[Página do projeto](https://ulissesflores.com/repositorios/mit507-yape-architecture-sim) · [ulissesflores.com](https://ulissesflores.com)

## Citação

Cite o artigo pelo DOI próprio, [`10.5281/zenodo.25533204`](https://doi.org/10.5281/zenodo.25533204)
(edição em português; a edição em inglês é
[`10.5281/zenodo.25533200`](https://doi.org/10.5281/zenodo.25533200)), e o pacote de replicação pelo
DOI de conceito [`10.5281/zenodo.18641335`](https://doi.org/10.5281/zenodo.18641335): ele cobre
todas as versões do pacote e sempre resolve para a release mais recente. Cada release também tem o
seu DOI de versão, listado no registro do Zenodo.

```bibtex
@techreport{flores2026isolation,
  author      = {Flores, Carlos Ulisses},
  title       = {O preço do isolamento: quando dividir um serviço em células compensa},
  institution = {Codex Hash Research Laboratory},
  number      = {Codex Hash Research Report 2026-13},
  year        = {2026},
  doi         = {10.5281/zenodo.25533204},
}

@software{flores2026isolationpackage,
  author    = {Flores, Carlos Ulisses},
  title     = {The price of isolation: when splitting a service into cells pays off — replication package},
  version   = {3.0.0},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.18641335},
  url       = {https://github.com/ulissesflores/mit507-yape-architecture-sim},
}
```

Metadados legíveis por máquina: [`CITATION.cff`](CITATION.cff) · [`codemeta.json`](codemeta.json) ·
[`.zenodo.json`](.zenodo.json).

## Licença

- **Código** (`isolation/`, `scripts/`, `posthoc/`, `tests/`, `run_all.py`, `legacy/`): [Apache-2.0](LICENSE)
- **Conteúdo** (artigo, figuras, documentação, arte): [CC BY 4.0](LICENSES/CC-BY-4.0.txt)
- **Marca do laboratório** (`assets/brand/lab-lockup-*.png`): não licenciada para reuso; ver [`NOTICE`](NOTICE)

O licenciamento por arquivo segue a [REUSE](https://reuse.software/) ([`REUSE.toml`](REUSE.toml)).

## Referências-âncora

Entradas exatas da lista de referências do artigo (APA 7).

- Amazon Web Services. (2023). *Reducing the scope of impact with cell-based architecture* [White paper]. https://docs.aws.amazon.com/wellarchitected/latest/reducing-scope-of-impact-with-cell-based-architecture/reducing-scope-of-impact-with-cell-based-architecture.html
- Halfin, S., & Whitt, W. (1981). Heavy-traffic limits for queues with many exponential servers. *Operations Research, 29*(3), 567–588. https://doi.org/10.1287/opre.29.3.567
- MacCárthaigh, C. (2019). *Workload isolation using shuffle-sharding*. Amazon Builders' Library. https://aws.amazon.com/builders-library/workload-isolation-using-shuffle-sharding/
- Mitzenmacher, M. (2001). The power of two choices in randomized load balancing. *IEEE Transactions on Parallel and Distributed Systems, 12*(10), 1094–1104. https://doi.org/10.1109/71.963420
- Tsitsiklis, J. N., & Xu, K. (2012). On the power of (even a little) resource pooling. *Stochastic Systems, 2*(1), 1–66. https://doi.org/10.1287/11-SSY033

## Procedência e correção

O `mit507` no nome do repositório é um código de disciplina da American Global Tech University, sem
vínculo com o Massachusetts Institute of Technology. As versões 1.0.0 e 2.0.0 (fevereiro de 2026) foram
trabalho de curso e comparavam métricas e capacidades desiguais; a 3.0.0 as substitui. O código antigo
fica em [`legacy/`](legacy/) ([DOI](https://doi.org/10.5281/zenodo.18645894)); nenhum número dele é usado.
