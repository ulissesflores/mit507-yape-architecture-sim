<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-he-dark.svg">
  <img src="assets/brand/banner-he-light.svg" width="100%" alt="מחיר הבידוד: מתי משתלם לפצל שירות לתאים">
</picture>

<h3>בקיבולת שווה ובמדד אחד, פיצול שירות לתאים קונה בידוד רק דרך הנתב: פיצול לפי בקשה משלם בזנב ולא קונה דבר, זיקה לפי מפתח קונה בידוד ומשלמת בזנב בריבית, ו־shuffle sharding עם בחירה מבין שניים נשאר קרוב למאגר אחד בשניהם.</h3>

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

[English](README.md) · [Português (Brasil)](README.pt-BR.md) · [Español](README.es.md) · [Italiano](README.it.md) · **עברית**

</div>

> [!IMPORTANT]
> **ממצא.** עם 120 שרתים ומדד אחד (מההגעה ועד להשלמה או לכשל), על פני 34,020
> הרצות ברישום מוקדם: פיצול אקראי לפי בקשה מאריך את הזנב ככל שמוסיפים תאים ומפזר
> על כולם את הנזק של לקוח מורעל; זיקה לפי מפתח תוחמת את הנזק לכ־<span dir="ltr">1/*N*</span>
> מהלקוחות, אך חוסר האיזון של ה־hash מעמיס על תאים גם עם מפתחות אחידים (**אחוזון 99 של
> 439.7 לעומת 4.6 במאגר אחד כאשר <span dir="ltr">*N* = 60</span>**). נוסחה לכל לקוח שנקבעה לפני ההרצות צדקה
> בסימן של "לרכז או לדלל" ב־**21 מתוך 21** תצורות ברורות. shuffle sharding עם
> בחירה מבין שניים **משחזר 91% עד 98% מהזנב שאבד** והשאיר פחות לקוחות מעל תקציב
> השגיאות שלהם מאשר זיקה לפי מפתח ב־**24 מתוך 24** תצורות. שתי השערות משניות נכשלו והן
> מדווחות.

<div dir="rtl">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-he-dark.svg">
  <img src="assets/brand/findings-he-light.svg" width="100%" alt="שלושה ממצאים עם 60 תאים ועומס 0.8. זנב: אחוזון 99 של זמן השהייה במערכת הוא 4.6 במאגר אחד, 12.0 בפיצול לפי בקשה, 5.3 ב־shuffle sharding עם בחירה מבין שניים ו־439.7 בזיקה לפי מפתח. כלל הסימן: נוסחה שנקבעה לפני ההרצות חזתה איזה נתב משאיר פחות לקוחות מעל התקציב ב־21 מתוך 21 תצורות ברורות. shuffle sharding: פחות לקוחות מעל התקציב מאשר בזיקה לפי מפתח ב־24 מתוך 24 תצורות, תוך שחזור 91% עד 98% מהזנב.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/verify-dark.gif">
  <img src="assets/demo/verify-light.gif" width="100%" alt="הקלטת מסוף: ההקפאה של הרישום המוקדם ושתי חותמות הזמן מאומתות, הקבצים שפורסמו עוברים את בדיקות ה־SHA-256, וכל מספר המודפס בשתי מהדורות המאמר תואם את הפלטים">
</picture>

## המאמר

**The price of isolation: when splitting a service into cells pays off** (Codex Hash Research
Report 2026-13, גרסה 3.0.0).

| מהדורה | PDF | DOCX |
|---|---|---|
| **English** | [**paper-final-en.pdf**](docs/paper/paper-final-en.pdf) | [docx](docs/paper/paper-final-en.docx) |
| Português (Brasil) | [paper-final.pdf](docs/paper/paper-final.pdf) | [docx](docs/paper/paper-final.docx) |

אותו מודל, אותן הרצות ואותם מספרים בשתי המהדורות; קובצי ה־README בספרדית,
באיטלקית ובעברית מפנים למהדורה האנגלית.

## מה העבודה תורמת

1. **סרגל אחד לשני צדי הפשרה.** מדריכי הנדסה מתארים מה התאים קונים
   (תחום פגיעה חסום) ותורת התורים מתמחרת מה הם עולים (אובדן האיגום); כאן שניהם
   נמדדים באותה קיבולת כוללת, באותו מדד, נתב אחר נתב.
2. **צורות סגורות שמכריעות לפני הנתונים.** משוואות לעלות הזנב של הנתבים הסטטיים (פיצול לפי בקשה, זיקה לפי מפתח, round robin) ולשיעור
   הלקוחות שמעל תקציב השגיאות שלהם תחת לקוח מורעל (משוואות 1 עד 9 במאמר),
   ששימשו לבחירה ולקביעת הסימן של כל תצורה שנבדקה מתוך הפרמטרים בלבד; כלל הסימן
   התקיים ב־21 מתוך 21 תצורות ברורות, כולל היפוך כשהתקציב משתנה.
3. **סימולטור מדויק, מאומת וברישום מוקדם.** 19 שורות עם תשובה ידועה מול הצורות
   הסגורות, מוטנטים ופגמים שתולים שחייבים להיתפס, תוכנית ניתוח קפואה וחתומה
   בזמן, וכל מספר מודפס נבדק במבחן מול הפלטים.

## במבט אחד

| פריט | ערך |
|---|---|
| שירות | 120 שרתים זהים המחולקים ל־<span dir="ltr">*N* ∈ {1, 2, 4, 6, 12, 30, 60}</span> תאים; הגעות פואסון; שירות מעריכי ולוג־נורמלי |
| לקוחות | 1,000 מפתחות בפופולריות Zipf, מעריך 0, 0.8 או 1.1 |
| נתבים | פיצול אקראי (Bernoulli) לפי בקשה, אותו פיצול בין תאים חיים (בדיקת תקינות), round robin, זיקה לפי מפתח, shuffle sharding עם בחירה מבין שניים, shuffle sharding ללא בדיקת תקינות |
| קריסות | תא מת עם כל מה שבתוכו, מושבת במשך 20 זמני שירות ממוצעים ועולה מחדש ריק; קריסות בלתי תלויות או לקוח מורעל שבקשותיו הפגומות מפילות את התא שאליו הן מגיעות |
| מדדים | אחוזון 99 של זמן השהייה במערכת; שיעור הכשלים; שיעור הלקוחות ששיעור הכשלים שלהם עובר את תקציב השגיאות <span dir="ltr">*b* ∈ {.001, .01, .05, .1}</span> |
| רשת ההרצות | 18,900 הרצות ללא קריסות ו־15,120 עם קריסות; 30 חזרות לכל תצורה, מספרים אקראיים משותפים |
| היסק | זוגי לפי חזרה; Bonferroni בתוך כל משפחת השערות |
| רישום מוקדם | הוקפא ונחתם בזמן (RFC 3161 ו־OpenTimestamps) ב־2026-12-22 לפני ההרצה המאששת הראשונה |

## התחלה מהירה

</div>

<div dir="ltr">

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python run_all.py              # Track 1: a few minutes
```

</div>

<div dir="rtl">

הפלט הצפוי (השורות האחרונות):

</div>

<div dir="ltr">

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

</div>

<div dir="rtl">

`H4 FAIL` ו־`H5d FAIL` הם תוצאות, לא שגיאות: שתי השערות משניות שנכשלו ומדווחות
במאמר. `python run_all.py --full` גם מריץ מחדש את שתי רשתות ההרצות מהזרעים
הרשומים (כ־20 דקות על 14 ליבות) ודורש את אותם קבצים. חלופה ללא התקנה:
[מחברת ה־Colab](https://colab.research.google.com/github/ulissesflores/mit507-yape-architecture-sim/blob/main/colab/replication.ipynb).
מה כל חותם מוכיח ובאיזו רמת דיוק: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## תוצאות

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/fig3-cost-he-dark.png">
  <img src="assets/figures/fig3-cost-he.png" width="100%" alt="אחוזון 99 של זמן השהייה במערכת מול מספר התאים, בעומסים 0.8 ו־0.9, עם מפתחות אחידים. מאגר אחד נשאר על 4.6. זיקה לפי מפתח עוברת את 400 החל מ־30 תאים. פיצול לפי בקשה מגיע ל־12.0 ול־23.3 ב־60 תאים, round robin ל־7.1 ול־12.5, ו־shuffle sharding עם בחירה מבין שניים ל־5.3 ול־5.9.">
</picture>

| השערה | תפקיד | תוצאה |
|---|---|---|
| H1 הסימולטור משחזר את הצורות הסגורות | שער | **עברה**: 19 שורות, 5 מוטנטים, 10 מעברים, 5 פגמים שתולים |
| H2 ל־round robin זנב נמוך יותר מלפיצול לפי בקשה היכן שנוצר תור | משנית | **עברה**: 48 מתוך 48 |
| H3 משוואה (9) חוזה אם דילול או ריכוז משאיר פחות לקוחות מעל התקציב | **ראשית** | **עברה**: 21 מתוך 21 תצורות ברורות, עם היפוך <span dir="ltr">(*b* = .01: +.912; *b* = .1: −.088)</span> |
| H3c משוואה (9) מכוילת | משנית | **עברה**: 28 מתוך 28, שגיאה מרבית <span dir="ltr">.007</span> |
| H4 שיעור הכשלים תחת קריסות בלתי תלויות עוקב אחר משוואה (6) | משנית | **נכשלה**: 32 מתוך 72; כשל דיוק ב־*N* קטן, לא הטיה |
| H5 ‏shuffle sharding עם בחירה מבין שניים מנצח זיקה לפי מפתח | **ראשית** | **עברה**: (a) 24 מתוך 24, (b) 91% עד 98% מהזנב, (c) לפחות 96% יציב |
| H5d עם רעל תכוף, הבחירה מבין שניים מפסידה לזיקה | משנית | **נכשלה**: 7 מתוך 12 תצורות פנו בכיוון ההפוך |
| H6 בדיקת תקינות הופכת לקוח מורעל לקיבולת אבודה (משוואה 7) | **ראשית** | **עברה**: 16 מתוך 16 |

פסקי הדין המלאים: [`output/results.json`](output/results.json); איורים (SVG, PDF, PNG, אנגלית
ופורטוגזית): [`output/figures/`](output/figures/).

## מה נטען ומה לא

**נטען.** במודל הזה, בקיבולת שווה ובמדד אחד, הנתב קובע אם תאים קונים בידוד ומה
מחירם בזנב; משוואה (9) חוזה את הסימן של "לרכז או לדלל" מתוך הפרמטרים בלבד, היכן
שהיא מוגדרת; shuffle sharding עם בחירה מבין שניים נשאר קרוב למאגר אחד בזנב ולפני
זיקה לפי מפתח בלקוחות שנפגעו, בתנאים שנמדדו; שליחה לתאים חיים בלבד הופכת לקוח
מורעל תכוף לקיבולת אבודה, בניצולת שמשוואה (7) חוזה.

**לא נטען.** זהו מודל, לא טלמטריה: אין ניסיונות חוזרים, סופות ניסיונות או מצבים
מטא־יציבים, קריסות הורגות את העבודה שבתהליך והתאים עולים מחדש ריקים. הורצו רק
120 שרתים, השבתה של 20 יחידות ושתי מחלקות קריסה. האישוש של H3 תקף בעומס 0.8
עם מפתחות אחידים: ב־164 מתוך 192 תצורות נוסחת הזיקה לא הייתה מוגדרת משום
שהתא המורעל אינו יציב בחזרה כלשהי. מספרי הזנב הם ביחידות של זמן שירות ממוצע,
לא במילישניות של מערכת אמיתית.

**קפוא.** הרישום המוקדם, הקוד שהוא רושם את ה־hash שלו, הסביבה הנעולה, רשומות
האימות וההרצות המאששות. שינוי בניתוח הוא גרסה חדשה עם רישום מוקדם חדש.

## שלמות

</div>

<div dir="ltr">

```bash
python scripts/freeze_prereg.py --check-stamped   # frozen code and record; RFC 3161 and OpenTimestamps proofs
sha256sum -c SHA256SUMS                           # runs, analysis, post hoc table, printed numbers
```

</div>

<div dir="rtl">

הקובץ החתום בזמן הוא `data/preregistration.sha256`: הוא מכיל את ה־SHA-256 של
`data/PREREGISTRATION.md` (`0fd84c3f…6ccb98`, הערך המודפס במאמר) ושל
`data/prereg-code.sha256`, רשימת הקוד והרשומות הקפואים. FreeTSA חתם אותו ב־2026-12-22
בשעה 05:58:15 UTC (RFC 3161), ו־OpenTimestamps מעגן אותו ב־Bitcoin. ה־CI חוזר על מסלול 1 בכל
push.

## מקור ותיקון

המאגר הזה התחיל כעבודה אקדמית בקורס (גרסאות 1.0.0 ו־2.0.0, פברואר 2026;
גרסה 2.0.0 היא
[DOI 10.5281/zenodo.18645894](https://doi.org/10.5281/zenodo.18645894)). אותו מחקר השווה
גדלים שאינם שקולים: הזמן של המונולית עד להשלמה במסד הנתונים מול הזמן של התאים עד לאישור
הקבלה, בלי ההשלמה ברקע; 50 משבצות מול 100; וקנס שירות של ×5 שהוטל על המונולית בלבד. שתי
הזרועות היו בעומס יתר (ניצולת 2.27 ו־1.13), הנתון "100.8% הושלמו" חילק את אישורי הקבלה בקצב
ההגעה × אופק הזמן, וכל המספרים הגיעו מזרע אחד, ללא מבחנים. כשמודדים עד להשלמה עמידה, רק 25%
עד 32% מהעסקאות של התאים הסתיימו בתוך 1 s. גרסה 3.0.0 מחליפה אותו במחקר שלמעלה: אותה
קיבולת, מדד אחד מההגעה ועד להשלמה או לכשל, 30 חזרות, אימות מול צורות סגורות ותוכנית ניתוח
קפואה. הקוד הקודם נשמר ללא שינוי ב־[`legacy/`](legacy/), בתגיות `v1.0.0` ו־`v2.0.0`
ובהיסטוריית ה־git, וכך גם ה־PDF של עבודת הקורס; אף אחד ממספריו אינו בשימוש חוזר.

## מבנה

</div>

<div dir="ltr">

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

</div>

<div dir="rtl">

## המחבר

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lab-lockup-dark.png">
  <img src="assets/brand/lab-lockup-light.png" width="300" alt="Codex Hash Research Laboratory">
</picture>

**Carlos Ulisses Flores** — CTO וחוקר ראשי, Codex Hash Research Laboratory.

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--6034--7765-a6ce39.svg)](https://orcid.org/0000-0002-6034-7765)
[![Website](https://img.shields.io/badge/web-ulissesflores.com-blue.svg)](https://ulissesflores.com/research/)
[![Lattes](https://img.shields.io/badge/Lattes-6905246706890561-green.svg)](https://lattes.cnpq.br/6905246706890561)

## ציטוט

צטטו את המאמר לפי ה־DOI שלו, [`10.5281/zenodo.25533200`](https://doi.org/10.5281/zenodo.25533200)
(המהדורה האנגלית; המהדורה הפורטוגזית היא
[`10.5281/zenodo.25533204`](https://doi.org/10.5281/zenodo.25533204)), ואת חבילת השחזור לפי ה־DOI של
המושג [`10.5281/zenodo.18641335`](https://doi.org/10.5281/zenodo.18641335): הוא מכסה את כל גרסאות
החבילה ומפנה תמיד לשחרור האחרון. לכל שחרור יש גם DOI גרסה משלו, הרשום ברשומת Zenodo.

</div>

<div dir="ltr">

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

</div>

<div dir="rtl">

מטא־נתונים קריאים למכונה: [`CITATION.cff`](CITATION.cff) · [`codemeta.json`](codemeta.json) ·
[`.zenodo.json`](.zenodo.json).

## רישיון

- **קוד** (`isolation/`, `scripts/`, `posthoc/`, `tests/`, `run_all.py`, `legacy/`): [Apache-2.0](LICENSE)
- **תוכן** (מאמר, איורים, תיעוד, עיצוב): [CC BY 4.0](LICENSES/CC-BY-4.0.txt)
- **סימן המעבדה** (`assets/brand/lab-lockup-*.png`): אינו מורשה לשימוש חוזר; ראו [`NOTICE`](NOTICE)

הרישוי לכל קובץ לפי [REUSE](https://reuse.software/) ([`REUSE.toml`](REUSE.toml)).

## מקורות עוגן

רשומות מדויקות מרשימת המקורות של המאמר (APA 7).

</div>

<div dir="ltr">

- Amazon Web Services. (2023). *Reducing the scope of impact with cell-based architecture* [White paper]. https://docs.aws.amazon.com/wellarchitected/latest/reducing-scope-of-impact-with-cell-based-architecture/reducing-scope-of-impact-with-cell-based-architecture.html
- Halfin, S., & Whitt, W. (1981). Heavy-traffic limits for queues with many exponential servers. *Operations Research, 29*(3), 567–588. https://doi.org/10.1287/opre.29.3.567
- MacCárthaigh, C. (2019). *Workload isolation using shuffle-sharding*. Amazon Builders' Library. https://aws.amazon.com/builders-library/workload-isolation-using-shuffle-sharding/
- Mitzenmacher, M. (2001). The power of two choices in randomized load balancing. *IEEE Transactions on Parallel and Distributed Systems, 12*(10), 1094–1104. https://doi.org/10.1109/71.963420
- Tsitsiklis, J. N., & Xu, K. (2012). On the power of (even a little) resource pooling. *Stochastic Systems, 2*(1), 1–66. https://doi.org/10.1287/11-SSY033

</div>
