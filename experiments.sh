#!/usr/bin/env bash
# Full experiment grid. Run from the repo root after `python data.py --all`.
# Order matters: llm_full first fills the LLM cache, so every later run reuses those labels
# (no extra API cost, and every method sees exactly the same LLM labels).
#
#   SEEDS        seeds for the main groups              (default "0 1 2")
#   PART_SEEDS   seeds for the Part 5 / Part 6 groups   (default "0"; they are many, add seeds if time allows)
#   EXTRA        options added to every run, e.g.
#                EXTRA="--bert_name distilbert-base-uncased --max_len 128"   faster BERT
#                EXTRA="--model logreg"                                       fast CPU run (Part 6 is skipped)
set -euo pipefail

SEEDS="${SEEDS:-0 1 2}"
PART_SEEDS="${PART_SEEDS:-0}"
EXTRA="${EXTRA:-}"
R="python run.py --task all --skip_existing $EXTRA"

# ---- main table ----
$R --method llm_full  --seeds 0
$R --method gold_full --seeds 0
$R --method random    --seeds $SEEDS
$R --method lts       --seeds $SEEDS
$R --method hybrid    --seeds $SEEDS
$R --method hybrid --density 0.95 --seeds $SEEDS

# ---- Part 5: label cleaning and minority expansion (on top of Hybrid) ----
$R --method hybrid --clean drop                 --seeds $PART_SEEDS
$R --method hybrid --clean relabel              --seeds $PART_SEEDS   # re-asks flagged items with gpt-4o
$R --method hybrid --expand 0.25                --seeds $PART_SEEDS
$R --method hybrid --expand 0.25 --synthetic 5  --seeds $PART_SEEDS

# ---- Part 6: imbalance-aware losses (BERT only) ----
if [[ "$EXTRA" != *logreg* ]]; then
  for loss in focal asl supcon; do
    $R --method hybrid --loss $loss --seeds $PART_SEEDS
  done
fi

python visualize.py
