<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-it-dark.svg">
  <img src="assets/brand/banner-it-light.svg" width="100%" alt="Il prezzo dell'isolamento: quando conviene dividere un servizio in celle">
</picture>

<h3>A parità di capacità e con una sola metrica, dividere un servizio in celle compra isolamento solo attraverso il router: la suddivisione per richiesta paga la coda e non compra nulla, l'affinità per chiave compra isolamento e paga la coda con gli interessi, e lo shuffle sharding con scelta tra due resta vicino al gruppo unico su entrambi.</h3>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18641335.svg)](https://doi.org/10.5281/zenodo.18641335)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Content: CC BY 4.0](https://img.shields.io/badge/content-CC%20BY%204.0-lightgrey.svg)](LICENSES/CC-BY-4.0.txt)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-174%20passing-brightgreen.svg)](tests/)
[![Pre-registered](https://img.shields.io/badge/pre--registered-RFC%203161%20%2B%20OpenTimestamps-informational.svg)](data/PREREGISTRATION.md)
[![Seals](https://img.shields.io/badge/reproducible-SHA--256%20seals-informational.svg)](REPRODUCIBILITY.md)
[![CI](https://github.com/ulissesflores/mit507-yape-architecture-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/ulissesflores/mit507-yape-architecture-sim/actions/workflows/ci.yml)
[![REUSE status](https://api.reuse.software/badge/github.com/ulissesflores/mit507-yape-architecture-sim)](https://api.reuse.software/info/github.com/ulissesflores/mit507-yape-architecture-sim)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/ulissesflores/mit507-yape-architecture-sim/badge)](https://securityscorecards.dev/viewer/?uri=github.com/ulissesflores/mit507-yape-architecture-sim)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18550/badge)](https://www.bestpractices.dev/projects/18550)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ulissesflores/mit507-yape-architecture-sim/blob/main/colab/replication.ipynb)

[English](README.md) · [Português (Brasil)](README.pt-BR.md) · [Español](README.es.md) · **Italiano** · [עברית](README.he.md)

</div>

> [!IMPORTANT]
> **Risultato.** Con 120 server e una sola metrica (dall'arrivo al completamento o al fallimento),
> su 34.020 esecuzioni preregistrate: la suddivisione casuale per richiesta allunga la coda man mano
> che si aggiungono celle e distribuisce su tutti il danno di un cliente avvelenato; l'affinità per
> chiave confina quel danno a circa 1/*N* dei clienti, ma lo squilibrio dell'hash sovraccarica le
> celle anche con chiavi uniformi (**99° percentile di 439,7 contro 4,6 del gruppo unico con
> *N* = 60**). Una formula per cliente fissata prima delle esecuzioni ha indovinato il segno di
> "concentrare o diluire" in **21 su 21** configurazioni chiare. Lo shuffle sharding con scelta tra
> due **recupera dal 91% al 98% della coda persa** e ha lasciato meno clienti oltre il loro budget di
> errore rispetto all'affinità per chiave in **24 su 24** configurazioni. Due ipotesi secondarie sono
> fallite e sono riportate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-it-dark.svg">
  <img src="assets/brand/findings-it-light.svg" width="100%" alt="Tre risultati con 60 celle e carico 0,8. Coda: il 99° percentile del tempo nel sistema è 4,6 per il gruppo unico, 12,0 per la suddivisione per richiesta, 5,3 per lo shuffle sharding con scelta tra due e 439,7 per l'affinità per chiave. Regola del segno: una formula fissata prima delle esecuzioni ha previsto quale router lascia meno clienti oltre il budget in 21 su 21 configurazioni chiare. Shuffle sharding: meno clienti oltre il budget rispetto all'affinità per chiave in 24 su 24 configurazioni, recuperando dal 91% al 98% della coda.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/verify-dark.gif">
  <img src="assets/demo/verify-light.gif" width="100%" alt="Registrazione del terminale: il congelamento della preregistrazione e le due marche temporali risultano verificati, i file pubblicati superano i controlli SHA-256 e ogni numero stampato nelle due edizioni dell'articolo coincide con gli output">
</picture>

## Articolo

**The price of isolation: when splitting a service into cells pays off** (Codex Hash Research
Report 2026-13, versione 3.0.0).

| Edizione | PDF | DOCX |
|---|---|---|
| **English** | [**paper-final-en.pdf**](docs/paper/paper-final-en.pdf) | [docx](docs/paper/paper-final-en.docx) |
| Português (Brasil) | [paper-final.pdf](docs/paper/paper-final.pdf) | [docx](docs/paper/paper-final.docx) |

Stesso modello, stesse esecuzioni e stessi numeri in entrambe le edizioni; i README in spagnolo,
italiano ed ebraico rimandano all'edizione inglese.

## Che cosa apporta

1. **Un solo metro per i due lati del compromesso.** Le guide di ingegneria descrivono che cosa
   comprano le celle (un raggio di guasto limitato) e la teoria delle code dà un prezzo a che cosa
   costano (aggregazione perduta); qui entrambi sono misurati a parità di capacità totale, con la
   stessa metrica, router per router.
2. **Forme chiuse che decidono prima dei dati.** Equazioni per il costo in coda dei router statici (suddivisione per richiesta, affinità per chiave, round robin) e per
   la quota di clienti oltre il loro budget di errore con un cliente avvelenato (Equazioni da 1 a 9
   dell'articolo), usate per scegliere e dare il segno a ogni configurazione testata a partire dai
   soli parametri; la regola del segno ha retto in 21 su 21 configurazioni chiare, compresa
   un'inversione al variare del budget.
3. **Un simulatore esatto, validato e preregistrato.** 19 righe a risposta nota contro le forme
   chiuse, mutanti e difetti piantati che devono essere scoperti, un piano di analisi congelato e
   marcato temporalmente, e ogni numero stampato verificato da un test contro le uscite.

## In sintesi

| Voce | Valore |
|---|---|
| Servizio | 120 server identici divisi in *N* ∈ {1, 2, 4, 6, 12, 30, 60} celle; arrivi di Poisson; servizio esponenziale e lognormale |
| Clienti | 1.000 chiavi con popolarità Zipf, esponente 0, 0,8 o 1,1 |
| Router | suddivisione casuale (Bernoulli) per richiesta, la stessa tra le celle vive (controllo di integrità), round robin, affinità per chiave, shuffle sharding con scelta tra due, shuffle sharding senza controllo di integrità |
| Arresti | una cella muore con tutto ciò che contiene, resta fuori per 20 tempi medi di servizio e riparte vuota; arresti indipendenti o un cliente avvelenato le cui richieste difettose fanno cadere la cella in cui arrivano |
| Metriche | 99° percentile del tempo nel sistema; frazione di fallimenti; quota di clienti la cui frazione di fallimenti supera un budget di errore *b* ∈ {,001, ,01, ,05, ,1} |
| Griglia | 18.900 esecuzioni senza arresti e 15.120 con arresti; 30 repliche per configurazione, numeri casuali comuni |
| Inferenza | appaiata per replica; Bonferroni entro ogni famiglia di ipotesi |
| Preregistrazione | congelata e marcata temporalmente (RFC 3161 e OpenTimestamps) il 2026-12-22, prima della prima esecuzione confermativa |

## Avvio rapido

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python run_all.py              # Track 1: a few minutes
```

Uscita attesa (ultime righe):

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

`H4 FAIL` e `H5d FAIL` sono risultati, non errori: due ipotesi secondarie fallite e riportate
nell'articolo. `python run_all.py --full` riesegue anche le due griglie dai semi registrati (circa
20 minuti su 14 core) e richiede gli stessi file. Alternativa senza installazione: il
[notebook Colab](https://colab.research.google.com/github/ulissesflores/mit507-yape-architecture-sim/blob/main/colab/replication.ipynb).
Che cosa prova ogni sigillo e con quale precisione: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Risultati

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/fig3-cost-it-dark.png">
  <img src="assets/figures/fig3-cost-it.png" width="100%" alt="99° percentile del tempo nel sistema rispetto al numero di celle, con carichi 0,8 e 0,9 e chiavi uniformi. Il gruppo unico resta a 4,6. L'affinità per chiave supera 400 da 30 celle in poi. La suddivisione per richiesta arriva a 12,0 e 23,3 con 60 celle, il round robin a 7,1 e 12,5, e lo shuffle sharding con scelta tra due a 5,3 e 5,9.">
</picture>

| Ipotesi | Ruolo | Risultato |
|---|---|---|
| H1 il simulatore riproduce le forme chiuse | cancello | **superata**: 19 righe, 5 mutanti, 10 transizioni, 5 difetti piantati |
| H2 il round robin ha una coda più bassa della suddivisione per richiesta dove si accoda | secondaria | **superata**: 48 su 48 |
| H3 l'Equazione (9) prevede se diluire o concentrare lascia meno clienti oltre il budget | **primaria** | **superata**: 21 su 21 configurazioni chiare, con un'inversione (+,912 con *b* = ,01, −,088 con *b* = ,1) |
| H3c l'Equazione (9) è calibrata | secondaria | **superata**: 28 su 28, errore massimo ,007 |
| H4 la frazione di fallimenti con arresti indipendenti segue l'Equazione (6) | secondaria | **fallita**: 32 su 72; un difetto di precisione con *N* piccolo, non una distorsione |
| H5 lo shuffle sharding con scelta tra due batte l'affinità per chiave | **primaria** | **superata**: (a) 24 su 24, (b) dal 91% al 98% della coda, (c) almeno il 96% stabile |
| H5d con veleno frequente, la scelta tra due perde contro l'affinità | secondaria | **fallita**: 7 su 12 configurazioni sono andate in direzione opposta |
| H6 il controllo di integrità trasforma un cliente avvelenato in capacità persa (Equazione 7) | **primaria** | **superata**: 16 su 16 |

Verdetti completi: [`output/results.json`](output/results.json); figure (SVG, PDF, PNG, inglese e
portoghese): [`output/figures/`](output/figures/).

## Che cosa si afferma e che cosa no

**Si afferma.** In questo modello, a parità di capacità e con una sola metrica, il router decide se
le celle comprano isolamento e quanto costano in coda; l'Equazione (9) prevede il segno di
"concentrare o diluire" dai soli parametri, dove è definita; lo shuffle sharding con scelta tra due è
rimasto vicino al gruppo unico in coda e davanti all'affinità per chiave quanto a clienti colpiti
nelle condizioni misurate; inviare solo alle celle vive trasforma un cliente avvelenato frequente in
capacità persa, all'utilizzazione prevista dall'Equazione (7).

**Non si afferma.** Questo è un modello, non telemetria: non ci sono nuovi tentativi, tempeste di
ripetizioni né stati metastabili, gli arresti uccidono il lavoro in corso e le celle ripartono vuote.
Sono stati eseguiti solo 120 server, un'interruzione di 20 unità e due classi di arresto. La conferma
di H3 vale con carico 0,8 e chiavi uniformi: in 164 su 192 configurazioni la formula dell'affinità è
risultata indefinita perché la cella avvelenata è instabile in qualche replica. I numeri di coda sono
in unità di tempo medio di servizio, non in millisecondi di un sistema reale.

**Congelato.** La preregistrazione, il codice di cui registra l'hash, l'ambiente bloccato, i registri
di validazione e le esecuzioni confermative. Un cambiamento all'analisi è una nuova versione con una
nuova preregistrazione.

## Integrità

```bash
python scripts/freeze_prereg.py --check-stamped   # frozen code and record; RFC 3161 and OpenTimestamps proofs
sha256sum -c SHA256SUMS                           # runs, analysis, post hoc table, printed numbers
```

Il file marcato temporalmente è `data/preregistration.sha256`: contiene lo SHA-256 di
`data/PREREGISTRATION.md` (`0fd84c3f…6ccb98`, il valore stampato nell'articolo) e quello di
`data/prereg-code.sha256`, l'elenco del codice e dei registri congelati. FreeTSA lo ha marcato il
2026-12-22 alle 05:58:15 UTC (RFC 3161) e OpenTimestamps lo ancora in Bitcoin. La CI ripete il
Percorso 1 a ogni push.

## Provenienza e correzione

Questo repository è nato come lavoro accademico di corso (versioni 1.0.0 e 2.0.0, febbraio 2026;
la versione 2.0.0 è il
[DOI 10.5281/zenodo.18645894](https://doi.org/10.5281/zenodo.18645894)). Quello studio confrontava
grandezze disuguali: il tempo del monolite fino al completamento sul database contro il tempo delle
celle fino alla presa in carico, senza il completamento in background; 50 slot contro 100; e una
penalità di servizio di ×5 applicata solo al monolite. Entrambi i bracci erano sovraccarichi
(utilizzazione di 2,27 e 1,13), il dato "100,8% completate" divideva le prese in carico per tasso di
arrivo × orizzonte, e tutti i numeri venivano da un solo seme, senza test. Misurate fino al
completamento durevole, solo dal 25% al 32% delle transazioni delle celle terminavano entro 1 s. La
versione 3.0.0 lo sostituisce con lo studio qui sopra: stessa capacità, una sola metrica dall'arrivo
al completamento o al fallimento, 30 repliche, validazione con forme chiuse e un piano di analisi
congelato. Il codice precedente resta invariato in [`legacy/`](legacy/), ai tag `v1.0.0` e `v2.0.0` e
nella cronologia di git, come pure il PDF del lavoro di corso; nessuno dei suoi numeri è riutilizzato.

## Struttura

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

## Autore

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lab-lockup-dark.png">
  <img src="assets/brand/lab-lockup-light.png" width="300" alt="Codex Hash Research Laboratory">
</picture>

**Carlos Ulisses Flores** — CTO e ricercatore capo, Codex Hash Research Laboratory.

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--6034--7765-a6ce39.svg)](https://orcid.org/0000-0002-6034-7765)
[![Website](https://img.shields.io/badge/web-ulissesflores.com-blue.svg)](https://ulissesflores.com/research/)
[![Lattes](https://img.shields.io/badge/Lattes-6905246706890561-green.svg)](https://lattes.cnpq.br/6905246706890561)

## Citazione

Citare l'articolo con il suo DOI,
[`10.5281/zenodo.25533200`](https://doi.org/10.5281/zenodo.25533200) (edizione inglese; l'edizione
portoghese è [`10.5281/zenodo.25533204`](https://doi.org/10.5281/zenodo.25533204)), e il pacchetto
di replicazione con il DOI di concetto
[`10.5281/zenodo.18641335`](https://doi.org/10.5281/zenodo.18641335): copre tutte le versioni del
pacchetto e rimanda sempre alla release più recente. Ogni release ha anche il proprio DOI di
versione, elencato nel record di Zenodo.

```bibtex
@techreport{flores2026isolation,
  author      = {Flores, Carlos Ulisses},
  title       = {The price of isolation: when splitting a service into cells pays off},
  institution = {Codex Hash Research Laboratory},
  number      = {Codex Hash Research Report 2026-13},
  year        = {2026},
  doi         = {10.5281/zenodo.25533200},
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

Metadati leggibili dalle macchine: [`CITATION.cff`](CITATION.cff) · [`codemeta.json`](codemeta.json) ·
[`.zenodo.json`](.zenodo.json).

## Licenza

- **Codice** (`isolation/`, `scripts/`, `posthoc/`, `tests/`, `run_all.py`, `legacy/`): [Apache-2.0](LICENSE)
- **Contenuti** (articolo, figure, documentazione, grafica): [CC BY 4.0](LICENSES/CC-BY-4.0.txt)
- **Marchio del laboratorio** (`assets/brand/lab-lockup-*.png`): non concesso in licenza per il riuso; vedere [`NOTICE`](NOTICE)

La licenza per file segue [REUSE](https://reuse.software/) ([`REUSE.toml`](REUSE.toml)).

## Riferimenti principali

Voci esatte dall'elenco dei riferimenti dell'articolo (APA 7).

- Amazon Web Services. (2023). *Reducing the scope of impact with cell-based architecture* [White paper]. https://docs.aws.amazon.com/wellarchitected/latest/reducing-scope-of-impact-with-cell-based-architecture/reducing-scope-of-impact-with-cell-based-architecture.html
- Halfin, S., & Whitt, W. (1981). Heavy-traffic limits for queues with many exponential servers. *Operations Research, 29*(3), 567–588. https://doi.org/10.1287/opre.29.3.567
- MacCárthaigh, C. (2019). *Workload isolation using shuffle-sharding*. Amazon Builders' Library. https://aws.amazon.com/builders-library/workload-isolation-using-shuffle-sharding/
- Mitzenmacher, M. (2001). The power of two choices in randomized load balancing. *IEEE Transactions on Parallel and Distributed Systems, 12*(10), 1094–1104. https://doi.org/10.1109/71.963420
- Tsitsiklis, J. N., & Xu, K. (2012). On the power of (even a little) resource pooling. *Stochastic Systems, 2*(1), 1–66. https://doi.org/10.1287/11-SSY033
