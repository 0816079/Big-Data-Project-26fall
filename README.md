# Generalized Framework for Multi-Domain Data Triage

Extends Learn-to-Sample (LTS) with hybrid search, a density filter, LLM-label cleaning, minority
expansion and imbalance-aware losses, and evaluates it on text benchmarks with natural and
downsampled positive rates.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the repo root:

```
OPENAI_API_KEY=sk-...
```
Download the three datasets and place them in `data/raw/`

| Dataset | Source | put these files at|
|---|---|---|
| R52 | [Kaggle: Reuters-21578](https://www.kaggle.com/datasets/thedevastator/uncovering-financial-insights-with-the-reuters-2) | `data/raw/r52/ModApte_train.csv`, `data/raw/r52/ModApte_test.csv` |
| WebKB | [CMU WebKB](https://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-20/www/data/) (`webkb-data.gtar.gz`) | `data/raw/webkb/webkb/<class>/<university>/<page>` |
| Emotions | [Kaggle: Emotions dataset for NLP](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp) | `data/raw/emotions/train.txt`, `val.txt`, `test.txt` |


Unzip `data.zip` into the repo root so the raw data sits in `data/raw/{r52,webkb,emotions}`.

## 1. Build the tasks

```bash
python data.py --all                      # the six tasks of the main experiment
python data.py --list --dataset webkb     # class frequencies
python data.py --dataset webkb --label project --rate 0.01   # any other task
```

Each task is one-vs-rest (one class positive, all others negative). The test split (20%, stratified)
is drawn **before** downsampling and stays at the natural rate, so every rate of a dataset is
evaluated on the same test set. Only the pool is downsampled.

| Task | Pool | Pool positives | Test (gold) |
|---|---|---|---|
| r52_crude_nat | 6,594 | 253 (3.8%) | 1,649 (63 pos) |
| r52_crude_p1 | 6,405 | 64 (1.0%) | 1,649 (63 pos) |
| webkb_project_nat | 6,518 | 397 (6.1%) | 1,630 (99 pos) |
| webkb_project_p5 | 6,443 | 322 (5.0%) | 1,630 (99 pos) |
| emotions_surprise_nat | 15,958 | 571 (3.6%) | 3,990 (143 pos) |
| emotions_surprise_p1 | 15,542 | 155 (1.0%) | 3,990 (143 pos) |

## 2. Run experiments

```bash
bash experiments.sh                       # full grid, then plots
```

or one group at a time:

| Group | Command | Purpose |
|---|---|---|
| LLM-full | `python run.py --task all --method llm_full --seeds 0` | LLM labels the whole pool: cost reference, ceiling for LLM labels. **Run first**: it fills the LLM cache. |
| Gold-full | `python run.py --task all --method gold_full --seeds 0` | Gold labels for the whole pool: ceiling, no LLM |
| Random | `python run.py --task all --method random` | Random sampling + LLM labels |
| LTS | `python run.py --task all --method lts` | Original LTS (Step 1 baseline) |
| Hybrid | `python run.py --task all --method hybrid` | LTS + hybrid search + entropy (Step 2) |
| Hybrid + density | `python run.py --task all --method hybrid --density 0.95` | Step 2 + density filter (Step 3) |

**Part 5** (label cleaning and minority expansion; works with any sampling method):

| Group | Command | What it does |
|---|---|---|
| Clean (drop) | `--method hybrid --clean drop` | Confident learning flags LLM labels that are likely wrong; they are left out of training |
| Clean (relabel) | `--method hybrid --clean relabel` | Flagged items are re-asked with a stronger LLM (`--relabel_model`, default gpt-4o) |
| Expansion | `--method hybrid --expand 0.25` | 25% of each batch goes to unlabeled items most similar to the verified positives |
| Expansion + synthetic | `--method hybrid --expand 0.25 --synthetic 5` | The LLM writes 5 example positives once; they are extra search seeds (never training data) |

Cleaning uses out-of-sample probabilities from a cross-validated logistic regression on the embeddings
(cleanlab's `filter_by="confident_learning"`; the `cleanlab` package is used if installed, otherwise the
same rule runs in numpy). Each round logs how many labels were flagged and how many of those were really
wrong (`flag_precision`, checked against gold), plus the accuracy of the labels used for training.

**Part 6** (training loss of BERT): `--loss focal`, `--loss asl` (asymmetric), `--loss supcon`
(cross-entropy + supervised contrastive on the [CLS] embedding). Default `ce` is the original weighted
cross-entropy. Check the losses once on your machine:

```bash
python model.py --selftest
```

Useful options (see `python run.py -h`):

- `--budget 1000 --batch 100` labels per run and per round
- `--seeds 0 1 2` random seeds
- `--model logreg` logistic regression on embeddings instead of BERT (minutes on a CPU instead of hours)
- `--bert_name distilbert-base-uncased --max_len 128` a faster BERT
- `--labeler gold` use gold labels instead of the LLM (free; for debugging)
- `--skip_existing` resume an interrupted grid

Results go to `results/<task>/<group>/seed<k>.json` (per-round metrics, cost, config).

**LLM cost.** Answers are cached in `results/llm_cache/` (keyed by model, prompt, task, text).
Labeling every pool item of the six tasks with gpt-4o-mini costs about $1.5 to $2. Each run reports
the cost of the labels it *requested*, so methods are compared fairly even when served from the cache.

## 3. Plot

```bash
python visualize.py
```

writes to `results/figures/`: `curve_f1.png`, `curve_pr_auc.png` (test metric vs labels, mean ± std over
seeds, LLM-full and Gold-full as dashed lines), `positives_found.png`, the same three plots for Part 5 and
Part 6 (`*_part5.png`, `*_part6.png`, each next to the method it builds on), and `summary.md` / `summary.csv`
(F1, PR-AUC, positives found, LLM labels, label accuracy, cost).

## Code layout

| File | Contents |
|---|---|
| `data.py` | dataset loaders, one-vs-rest task builder, downsampling |
| `features.py` | sentence embeddings, LDA clustering, BM25, hybrid (BM25 + dense, RRF) scores |
| `samplers.py` | Random, LTS (Thompson sampling over clusters), Hybrid sampler |
| `density.py` | density filter (removes near-duplicates in dense regions) |
| `cleaning.py` | Part 5: confident-learning label cleaning, minority expansion |
| `labels.py` | LLM labeler (OpenAI API, cached) and gold labeler |
| `model.py` | BERT classifier (as in LTS) with Part 6 losses, and a fast logistic-regression classifier |
| `run.py` | experiment runner |
| `visualize.py` | figures and summary table |
