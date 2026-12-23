<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-es-dark.svg">
  <img src="assets/brand/banner-es-light.svg" width="100%" alt="El precio del aislamiento: cuándo compensa dividir un servicio en células">
</picture>

<h3>Dividir un servicio en células puede contener a un cliente defectuoso. Lo que cuesta depende del enrutador y de cuán parejo es el uso de los clientes.</h3>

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

[English](README.md) · [Português (Brasil)](README.pt-BR.md) · **Español** · [Italiano](README.it.md) · [עברית](README.he.md)

</div>

> [!IMPORTANT]
> **Hallazgo.** En una simulación con servicio exponencial, 60 células y una carga del 80%, el shuffle
> sharding con elección de dos mantuvo el percentil 99 del tiempo en el sistema cerca del grupo único
> cuando los clientes eran igual de activos: 5,3 frente a 4,6 tiempos medios de servicio. Con actividad
> desigual entre los clientes (exponente de popularidad 0,8) llegó a 178,0, y el 7,9% de las solicitudes
> agotó el tiempo y no entra en esa cifra. Dos hipótesis secundarias fallaron y se informan abajo.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-es-dark.svg">
  <img src="assets/brand/findings-es-light.svg" width="100%" alt="Tres hallazgos. Cola, con 60 células, carga 0,8 y claves uniformes: el percentil 99 del tiempo en el sistema es 4,6 para el grupo único, 12,0 para el reparto por solicitud, 5,3 para el shuffle sharding con elección de dos y 439,7 para la afinidad por clave. Regla de signo: una fórmula fijada antes de las ejecuciones predijo qué enrutador deja menos clientes sobre el presupuesto en 21 de 21 configuraciones claras, todas con carga 0,8 y claves uniformes. Shuffle sharding: menos clientes sobre el presupuesto que con afinidad por clave en 24 de 24 configuraciones con veneno raro, de 12 a 60 células y presupuestos de error del 5% y 10%; con claves uniformes, recupera del 91% al 98% de la cola perdida en el reparto por solicitud.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/verify-dark.gif">
  <img src="assets/demo/verify-light.gif" width="100%" alt="Grabación de terminal: el congelamiento del prerregistro y los dos sellos de tiempo se verifican, los archivos publicados superan sus comprobaciones SHA-256 y cada número impreso en las dos ediciones del artículo coincide con las salidas">
</picture>

## Artículo

**The price of isolation: when splitting a service into cells pays off** (Codex Hash Research
Report 2026-13, versión 3.0.0).

| Edición | PDF | DOCX |
|---|---|---|
| **English** | [**paper-final-en.pdf**](docs/paper/paper-final-en.pdf) | [docx](docs/paper/paper-final-en.docx) |
| Português (Brasil) | [paper-final.pdf](docs/paper/paper-final.pdf) | [docx](docs/paper/paper-final.docx) |

Mismo modelo, mismas ejecuciones y mismos números en ambas ediciones; los README en español,
italiano y hebreo apuntan a la edición en inglés.

## Qué aporta

1. **Una sola regla para los dos lados del compromiso.** Las guías de ingeniería describen lo que
   compran las células (un alcance de fallo acotado) y la teoría de colas pone precio a lo que
   cuestan (agrupamiento perdido); aquí ambos se miden con la misma capacidad total, con la misma
   métrica, enrutador por enrutador.
2. **Fórmulas cerradas que deciden antes de los datos.** Ecuaciones para el coste de cola de los enrutadores estáticos (reparto por solicitud, afinidad por clave, round robin) y para la fracción de clientes por encima de su presupuesto de error ante un cliente
   envenenado (Ecuaciones 1 a 9 del artículo), usadas para elegir las configuraciones de la prueba
   de signo y predecir el signo de cada una solo a partir de los parámetros; la regla de signo se cumplió en 21 de 21 configuraciones
   claras, todas con carga 0,8 y claves uniformes, incluida una inversión cuando cambia el presupuesto.
3. **Un simulador exacto, validado y prerregistrado.** 19 filas de respuesta conocida frente a las
   fórmulas cerradas, mutantes y defectos plantados que deben detectarse, un plan de análisis
   congelado y sellado en el tiempo, y cada número impreso comprobado por una prueba contra las
   salidas.

## De un vistazo

| Elemento | Valor |
|---|---|
| Servicio | 120 servidores idénticos divididos en *N* ∈ {1, 2, 4, 6, 12, 30, 60} células; llegadas de Poisson; servicio exponencial y lognormal |
| Clientes | 1.000 claves con popularidad Zipf, exponente 0, 0,8 o 1,1 |
| Enrutadores | reparto aleatorio (Bernoulli) por solicitud, el mismo entre células vivas (comprobación de salud), round robin, afinidad por clave, shuffle sharding con elección de dos, shuffle sharding sin comprobación de salud |
| Caídas | una célula muere con todo lo que contiene, queda fuera durante 20 tiempos medios de servicio y reinicia vacía; caídas independientes o un cliente envenenado cuyas solicitudes defectuosas tumban la célula en la que caen |
| Métricas | percentil 99 del tiempo en el sistema; fracción de fallos; fracción de clientes cuya fracción de fallos supera un presupuesto de error *b* ∈ {0,001, 0,01, 0,05, 0,1} |
| Rejilla | 18.900 ejecuciones sin caídas y 15.120 con caídas; 30 réplicas por configuración, números aleatorios comunes |
| Inferencia | pareada por réplica; Bonferroni dentro de cada familia de hipótesis |
| Prerregistro | congelado y sellado en el tiempo (RFC 3161 y OpenTimestamps) el 2026-12-22, antes de la primera ejecución confirmatoria |

## Inicio rápido

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python run_all.py              # Track 1: a few minutes
```

Salida esperada (últimas líneas):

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

`H4 FAIL` y `H5d FAIL` son resultados, no errores: dos hipótesis secundarias que fallaron y se
informan en el artículo. `python run_all.py --full` también vuelve a ejecutar las dos rejillas a
partir de las semillas registradas (unos 20 minutos en 14 núcleos) y exige los mismos archivos.
Alternativa sin instalación: el
[cuaderno de Colab](https://colab.research.google.com/github/ulissesflores/mit507-yape-architecture-sim/blob/main/colab/replication.ipynb).
Qué prueba cada sello y con qué precisión: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Resultados

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/fig3-cost-es-dark.png">
  <img src="assets/figures/fig3-cost-es.png" width="100%" alt="Percentil 99 del tiempo en el sistema frente al número de células, con cargas 0,8 y 0,9 y claves uniformes. El grupo único se mantiene en 4,6. Con 30 y 60 células, la afinidad por clave está en 324,8 y 439,7 con carga 0,8, y en 432,6 y 455,2 con carga 0,9. El reparto por solicitud llega a 12,0 y 23,3 con 60 células, el round robin a 7,1 y 12,5, y el shuffle sharding con elección de dos a 5,3 y 5,9.">
</picture>

| Hipótesis | Papel | Resultado |
|---|---|---|
| H1 el simulador reproduce las fórmulas cerradas | puerta | **pasa**: 19 filas, 5 mutantes, 10 transiciones, 5 defectos plantados |
| H2 el round robin tiene menor cola que el reparto por solicitud donde hay espera | secundaria | **pasa**: 48 de 48 |
| H3 la Ecuación (9) predice si diluir o concentrar deja menos clientes sobre el presupuesto | **primaria** | **pasa**: 21 de 21 configuraciones claras, entre 192 (en 164 la fórmula queda indefinida), con una inversión (+0,912 con *b* = 0,01, −0,088 con *b* = 0,1) |
| H3c la Ecuación (9) está calibrada | secundaria | **pasa**: 28 de 28, error máximo 0,007 |
| H4 la fracción de fallos con caídas independientes sigue la Ecuación (6) | secundaria | **falla**: solo 32 de 72 células dentro del margen (se exigía el 90%); un fallo de precisión con *N* pequeño, no un sesgo |
| H5 el shuffle sharding con elección de dos supera a la afinidad por clave | **primaria** | **pasa**: (a) 24 de 24 con veneno raro, de 12 a 60 células y presupuestos del 5% y 10%, (b) con claves uniformes, del 91% al 98% de la cola perdida en el reparto por solicitud, (c) cola estacionaria en al menos el 96% de las ejecuciones en que la afinidad era inestable y había un reparto estable |
| H5d con veneno frecuente, la elección de dos pierde contra la afinidad | secundaria | **falla**: 7 de 12 configuraciones fueron en sentido contrario |
| H6 la comprobación de salud convierte a un cliente envenenado en capacidad perdida (Ecuación 7) | **primaria** | **pasa**: 16 de 16 |

**Dónde se sostiene la elección de dos.** Percentil 99 del tiempo en el sistema, en tiempos medios de
servicio, con carga 0,8 y servicio exponencial; entre paréntesis, el intervalo del 95% de la media de
30 ejecuciones. Los percentiles cubren solo las solicitudes atendidas: la que pasaría de 500 tiempos
medios de servicio cuenta como tiempo agotado.

| Popularidad de las claves | Células | Grupo único | Shuffle sharding, elección de dos | Afinidad por clave | Tiempo agotado: elección de dos / afinidad |
|---|---|---|---|---|---|
| uniforme | 30 | 4,6 | 4,7 (4,7–4,7) | 324,8 (282,1–367,5) | 0,0% / 2,4% |
| uniforme | 60 | 4,6 | 5,3 (5,3–5,3) | 439,7 (430,5–448,9) | 0,0% / 9,0% |
| exponente 0,8 | 30 | 4,6 | 5,0 (4,9–5,1) | 400,8 (362,8–438,7) | 0,0% / 30,2% |
| exponente 0,8 | 60 | 4,6 | 178,0 (109,3–246,7) | 436,4 (424,9–448,0) | 7,9% / 36,3% |
| exponente 1,1 | 30 | 4,6 | 364,1 (308,3–419,9) | 311,3 (237,3–385,3) | 25,6% / 49,9% |
| exponente 1,1 | 60 | 4,6 | 229,2 (162,6–295,8) | 387,0 (347,7–426,3) | 35,9% / 56,6% |

**Hasta dónde llega un cliente envenenado raro.** Fracción de clientes por encima de su presupuesto de
error, con carga 0,8 y claves uniformes.

| Células | Presupuesto de error | Reparto por solicitud | Shuffle sharding, elección de dos | Afinidad por clave |
|---|---|---|---|---|
| 12 | 1% | 100,0% | 2,9% | 8,8% |
| 12 | 10% | 0,0% | 0,5% | 8,8% |
| 60 | 1% | 40,4% | 0,7% | 17,0% |
| 60 | 10% | 0,0% | 0,0% | 16,7% |

Con el grupo único, todos los clientes superan ambos presupuestos. Con 12 células, el reparto por solicitud
deja a todos por encima del presupuesto estricto y a nadie por encima del holgado: esa es la inversión de H3.
La afinidad por clave alcanza a cerca de 1/*N* de los clientes con 12 células y a muchos más con 60.
Con un presupuesto del 0,1%, el orden se invierte con 12 células: el 31,4% de los clientes lo supera con la elección de dos y el 8,8% con la afinidad por clave.

Veredictos completos: [`output/results.json`](output/results.json); figuras (SVG, PDF, PNG, inglés y
portugués): [`output/figures/`](output/figures/).

## Qué se afirma y qué no

**Se afirma.** En este modelo, con la misma capacidad y una sola métrica, el enrutador decide si las
células compran aislamiento y cuánto cuestan en cola; la Ecuación (9) predice el signo de
"concentrar o diluir" solo a partir de los parámetros, donde está definida; el shuffle sharding con
elección de dos se mantuvo cerca del grupo único en cola con claves uniformes; con veneno raro, con cargas 0,8 y 0,9, exponente 0 o 0,8,
de 12 a 60 células y presupuestos de error del 5% y 10%, dejó menos clientes sobre el presupuesto que la afinidad por clave; enviar solo a células vivas convierte a un cliente
envenenado frecuente en capacidad perdida, en la utilización que predice la Ecuación (7).

**No se afirma.** Esto es un modelo, no telemetría: no hay reintentos, tormentas de reintentos ni
estados metaestables, las caídas matan el trabajo en curso y las células reinician vacías. Solo se
ejecutaron 120 servidores, una interrupción de 20 unidades y dos clases de caída. La confirmación de
H3 vale con carga 0,8 y claves uniformes: en 164 de 192 configuraciones la fórmula de afinidad quedó
indefinida porque la célula envenenada es inestable en alguna réplica. Los números de cola están en
unidades de tiempo medio de servicio, no en milisegundos de un sistema real.

**Congelado.** El prerregistro, el código cuyo hash registra, el entorno bloqueado, los registros de
validación y las ejecuciones confirmatorias. Un cambio en el análisis es una nueva versión con un
nuevo prerregistro.

## Integridad

```bash
python scripts/freeze_prereg.py --check-stamped   # frozen code and record; RFC 3161 and OpenTimestamps proofs
sha256sum -c SHA256SUMS                           # runs, analysis, post hoc table, printed numbers
```

El archivo sellado es `data/preregistration.sha256`: contiene el SHA-256 de
`data/PREREGISTRATION.md` (`0fd84c3f…6ccb98`, el valor impreso en el artículo) y el de
`data/prereg-code.sha256`, la lista del código y los registros congelados. FreeTSA lo selló el
2026-12-22 a las 05:58:15 UTC (RFC 3161) y OpenTimestamps lo ancla en Bitcoin. La CI repite la
Pista 1 en cada push.

## Estructura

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

**Carlos Ulisses Flores** — CTO e investigador jefe, Codex Hash Research Laboratory.

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--6034--7765-a6ce39.svg)](https://orcid.org/0000-0002-6034-7765)
[![Website](https://img.shields.io/badge/web-ulissesflores.com-blue.svg)](https://ulissesflores.com)
[![Lattes](https://img.shields.io/badge/Lattes-6905246706890561-green.svg)](https://lattes.cnpq.br/6905246706890561)

[Página del proyecto](https://ulissesflores.com/es/repositorios/mit507-yape-architecture-sim) · [ulissesflores.com](https://ulissesflores.com)

## Cita

Cite el artículo por su DOI propio,
[`10.5281/zenodo.25533200`](https://doi.org/10.5281/zenodo.25533200) (edición en inglés; la edición
en portugués es [`10.5281/zenodo.25533204`](https://doi.org/10.5281/zenodo.25533204)), y el paquete
de replicación por el DOI de concepto
[`10.5281/zenodo.18641335`](https://doi.org/10.5281/zenodo.18641335): cubre todas las versiones del
paquete y siempre resuelve a la publicación más reciente. Cada publicación tiene además su propio
DOI de versión, listado en el registro de Zenodo.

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

Metadatos legibles por máquina: [`CITATION.cff`](CITATION.cff) · [`codemeta.json`](codemeta.json) ·
[`.zenodo.json`](.zenodo.json).

## Licencia

- **Código** (`isolation/`, `scripts/`, `posthoc/`, `tests/`, `run_all.py`, `legacy/`): [Apache-2.0](LICENSE)
- **Contenido** (artículo, figuras, documentación, arte): [CC BY 4.0](LICENSES/CC-BY-4.0.txt)
- **Marca del laboratorio** (`assets/brand/lab-lockup-*.png`): sin licencia de reutilización; ver [`NOTICE`](NOTICE)

La licencia por archivo sigue [REUSE](https://reuse.software/) ([`REUSE.toml`](REUSE.toml)).

## Referencias ancla

Entradas exactas de la lista de referencias del artículo (APA 7).

- Amazon Web Services. (2023). *Reducing the scope of impact with cell-based architecture* [White paper]. https://docs.aws.amazon.com/wellarchitected/latest/reducing-scope-of-impact-with-cell-based-architecture/reducing-scope-of-impact-with-cell-based-architecture.html
- Halfin, S., & Whitt, W. (1981). Heavy-traffic limits for queues with many exponential servers. *Operations Research, 29*(3), 567–588. https://doi.org/10.1287/opre.29.3.567
- MacCárthaigh, C. (2019). *Workload isolation using shuffle-sharding*. Amazon Builders' Library. https://aws.amazon.com/builders-library/workload-isolation-using-shuffle-sharding/
- Mitzenmacher, M. (2001). The power of two choices in randomized load balancing. *IEEE Transactions on Parallel and Distributed Systems, 12*(10), 1094–1104. https://doi.org/10.1109/71.963420
- Tsitsiklis, J. N., & Xu, K. (2012). On the power of (even a little) resource pooling. *Stochastic Systems, 2*(1), 1–66. https://doi.org/10.1287/11-SSY033

## Procedencia y corrección

El `mit507` del nombre del repositorio es un código de asignatura de American Global Tech University,
sin vínculo con el Massachusetts Institute of Technology. Las versiones 1.0.0 y 2.0.0 (febrero de 2026)
fueron trabajo de curso y comparaban métricas y capacidades desiguales; la 3.0.0 las sustituye. El
código antiguo sigue en [`legacy/`](legacy/) ([DOI](https://doi.org/10.5281/zenodo.18645894)); no se usa
ninguno de sus números.
