"""Run one experiment group on one or more triage tasks.

Sampling methods (label a budget of items round by round, retrain after every round):
  random    random sampling + LLM labels           (shows that LTS sampling helps)
  lts       original LTS: LDA clusters + Thompson-sampling bandit   (Step 1 baseline)
  hybrid    LTS + hybrid BM25/dense retrieval + entropy              (Step 2)
  add --density 0.95 to drop near-duplicates before sampling         (Step 3)

Part 5 options (work with any sampling method):
  --clean drop       flag likely-wrong LLM labels (confident learning) and leave them out of training
  --clean relabel    re-ask flagged items with a stronger LLM (--relabel_model)
  --expand 0.25      spend 25% of each batch on unlabeled items closest to the verified positives
  --synthetic 5      ask the LLM for 5 example positives once, used as extra expansion seeds

Part 6 options (BERT only):
  --loss focal | asl | supcon        imbalance-aware training loss (default: weighted cross-entropy)

Reference points (label the whole pool at once, train once):
  llm_full  LLM labels every pool item: cost reference and ceiling for LLM labels
  gold_full gold labels for every pool item: ceiling, no LLM

Examples:
  python run.py --task r52_crude_nat --method lts
  python run.py --task all --method llm_full                      # run first: fills the LLM cache
  python run.py --task all --method hybrid --density 0.95
  python run.py --task all --method hybrid --clean drop --expand 0.25
  python run.py --task all --method hybrid --loss focal
  python run.py --task all --method lts --labeler gold --model logreg --seeds 0   # free, fast smoke test

Each run writes results/<task>/<tag>/seed<k>.json, which visualize.py reads.
"""
import os
import json
import time
import argparse
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

import data
from features import Encoder, lda_cluster, hybrid_scores
from samplers import Random, LTS, Hybrid
from density import density_filter
from labels import Labeler
from model import BERT, LogReg, LOSSES
from cleaning import find_label_issues, expansion_pick

SAMPLERS = {"random": Random, "lts": LTS, "hybrid": Hybrid}
FULL = ("llm_full", "gold_full")


# ---------------- cached per-task preprocessing ----------------
def prepare(task, a):
    """Load a task and its embeddings/clusters (cached under data/tasks/<task>/cache)."""
    pool, test, meta = data.load_task(task, a.data)
    texts, test_texts = pool.text.astype(str).to_numpy(), test.text.astype(str).to_numpy()
    cache = os.path.join(a.data, task, "cache")
    os.makedirs(cache, exist_ok=True)
    try:                                          # embeddings are cached per encoder
        import sentence_transformers  # noqa: F401
        tag = a.encoder.replace("/", "_")
    except ImportError:
        tag = "tfidf-lsa"
    emb_file = f"{cache}/emb_{tag}.npz"
    if os.path.exists(emb_file):
        z = np.load(emb_file)
        encoder = Encoder(list(texts), a.encoder, emb=z["pool"])
        test_emb = z["test"]
    else:
        print(f"  encoding {len(texts)} pool + {len(test_texts)} test texts ...", flush=True)
        encoder = Encoder(list(texts), a.encoder)
        test_emb = encoder.encode(list(test_texts))
        np.savez_compressed(emb_file, pool=encoder.emb, test=test_emb)
    clu_file = f"{cache}/lda_k{a.clusters}.npy"
    if os.path.exists(clu_file):
        clusters = np.load(clu_file)
    else:
        print(f"  clustering into {a.clusters} LDA topics ...", flush=True)
        clusters = lda_cluster(list(texts), a.clusters, seed=0)
        np.save(clu_file, clusters)
    lookup = dict(zip(texts, encoder.emb)) | dict(zip(test_texts, test_emb))
    return pool, test, meta, texts, test_texts, encoder, clusters, lookup


def make_model(a, encoder, lookup, seed):
    if a.model == "logreg":
        return LogReg(encoder, lookup, seed=seed)
    return BERT(name=a.bert_name, epochs=a.epochs, max_len=a.max_len, batch=a.bert_batch, seed=seed,
                loss=a.loss, gamma=a.focal_gamma, alpha=a.focal_alpha, gamma_neg=a.asl_gamma_neg, clip=a.asl_clip,
                supcon_weight=a.supcon_weight, supcon_temp=a.supcon_temp)


def evaluate(model, test_texts, test_gold):
    p = model.proba(list(test_texts))
    pred = (p >= 0.5).astype(int)
    return {"pr_auc": float(average_precision_score(test_gold, p)) if test_gold.sum() else None,
            "f1": float(f1_score(test_gold, pred, zero_division=0)),
            "precision": float(precision_score(test_gold, pred, zero_division=0)),
            "recall": float(recall_score(test_gold, pred, zero_division=0))}


# ---------------- one run ----------------
def run_one(task, seed, a, prep):
    pool, test, meta, texts, test_texts, encoder, clusters, lookup = prep
    gold, test_gold = pool.gold.to_numpy(int), test.gold.to_numpy(int)
    labeler = Labeler("gold" if a.method == "gold_full" else a.labeler, meta, model=a.llm_model,
                      price=(a.price_in, a.price_out), cache_dir=a.llm_cache, workers=a.workers)
    strong = None
    if a.clean == "relabel":
        strong = Labeler(a.labeler, meta, model=a.relabel_model, price=(a.relabel_price_in, a.relabel_price_out),
                         cache_dir=a.llm_cache, workers=a.workers)
    base = make_model(a, encoder, lookup, seed)

    eligible = np.ones(len(texts), bool)
    dens = None
    if a.density is not None:
        eligible, _ = density_filter(encoder.emb, thresh=a.density)
        dens = {"threshold": a.density, "kept": int(eligible.sum()), "removed": int((~eligible).sum()),
                "removed_positives": int(gold[~eligible].sum())}
        print(f"  density filter: removed {dens['removed']} items ({dens['removed_positives']} gold positives)")

    # Part 5: LLM-written example positives, used only as expansion seeds
    seeds_synth = np.zeros((0, encoder.emb.shape[1]))
    if a.synthetic > 0:
        examples = labeler.generate(a.synthetic)
        seeds_synth = encoder.encode(examples) if examples else seeds_synth
        print(f"  synthetic seeds: {len(examples)} examples from the LLM")

    rounds, t0 = [], time.time()
    labeled, y_lab = np.zeros(len(texts), bool), np.full(len(texts), -1)   # y_lab: labels as the LLM gave them
    y_use = np.full(len(texts), -1)                                         # labels used for training (after cleaning)
    relabeled = np.zeros(len(texts), bool)
    clean_log = {}

    def cost():
        return labeler.cost_usd + (strong.cost_usd if strong else 0.0)

    def train():
        """Part 5 cleaning (if on), then fit the classifier on the labeled items."""
        L = np.flatnonzero(labeled)
        y_use[L] = y_lab[L]
        keep = np.ones(len(L), bool)
        clean_log.clear()
        if a.clean != "none":
            flags = find_label_issues(encoder.emb[L], y_lab[L], seed=seed, min_per_class=a.clean_min_per_class)
            flags &= ~relabeled[L]                       # an item is re-asked at most once
            flagged = L[flags]
            clean_log.update(flagged=int(len(flagged)),
                             flag_precision=float((y_lab[flagged] != gold[flagged]).mean()) if len(flagged) else None)
            if a.clean == "relabel" and len(flagged):
                y_lab[flagged] = strong.label(texts[flagged], gold[flagged])
                relabeled[flagged] = True
                y_use[L] = y_lab[L]
            elif a.clean == "drop":
                keep = ~flags
                y_use[flagged] = -1
        T = L[keep]
        clean_log["train_size"] = int(len(T))
        clean_log["train_label_accuracy"] = float((y_use[T] == gold[T]).mean()) if len(T) else None
        return base.fit(texts[T], y_use[T])

    def log_round(it, model, extra=None):
        L = np.flatnonzero(labeled)
        found = L[gold[L] == 1]
        row = {"round": it, "labels": int(len(L)), "llm_positives": int(y_lab[L].sum()),
               "gold_positives_found": int(len(found)),
               "positive_clusters": int(len(np.unique(clusters[found]))),
               "label_accuracy": float((y_lab[L] == gold[L]).mean()) if len(L) else None,
               "cost_usd": round(cost(), 4), "seconds": round(time.time() - t0, 1)}
        row |= clean_log
        if model is not None:
            row |= evaluate(model, test_texts, test_gold)
        row |= extra or {}
        rounds.append(row)
        f1 = f"{row['f1']:.3f}" if "f1" in row else "  -  "
        fl = f"  flagged {row['flagged']:>3}" if "flagged" in row else ""
        print(f"  round {it:>2}  labels {row['labels']:>5}  pos found {row['gold_positives_found']:>4}"
              f"  F1 {f1}{fl}  ({row['seconds']}s)", flush=True)

    if a.method in FULL:
        idx = np.flatnonzero(eligible)
        y_lab[idx] = labeler.label(texts[idx], gold[idx])
        labeled[idx] = True
        log_round(0, train())
    else:
        retrieval = hybrid_scores(list(texts), encoder, meta["description"]) if a.method == "hybrid" else None
        sampler = SAMPLERS[a.method](seed=seed, clusters=clusters, retrieval=retrieval, prior=a.prior,
                                     w_ret=a.w_ret, w_ent=a.w_ent, quota=a.quota, epsilon=a.epsilon,
                                     reward_type=a.reward)
        model, it = None, 0
        while labeled.sum() < a.budget:
            unlabeled = eligible & ~labeled
            if not unlabeled.any():
                break
            n = int(min(a.batch, a.budget - labeled.sum()))
            # Part 5 minority expansion: seeds = verified positives (+ synthetic examples)
            seed_vecs = np.r_[encoder.emb[labeled & (y_use == 1)], seeds_synth]
            k = min(int(round(a.expand * n)), n - 1) if len(seed_vecs) else 0
            idx, arm, in_arm = sampler.select(n - k, unlabeled, model, texts, it)
            in_arm = np.asarray(in_arm, bool)
            if k:
                rest = unlabeled.copy()
                rest[idx] = False
                extra = expansion_pick(encoder.emb, np.flatnonzero(rest), seed_vecs, k)
                idx, in_arm = np.r_[idx, extra].astype(int), np.r_[in_arm, np.zeros(len(extra), bool)]
            lab = labeler.label(texts[idx], gold[idx])
            labeled[idx], y_lab[idx] = True, lab
            arm_lab = lab[in_arm]
            sampler.update(arm, int(arm_lab.sum()), float(arm_lab.mean()) if len(arm_lab) else None)
            model = train()
            last = labeled.sum() >= a.budget or not (eligible & ~labeled).any()
            evaluate_now = (it + 1) % a.eval_every == 0 or last
            log_round(it, model if evaluate_now else None, {"arm": int(arm), "expanded": int(k)})
            it += 1

    final = next(r for r in reversed(rounds) if "f1" in r)
    stats = labeler.stats() | {"cost_usd": round(cost(), 4)}
    if strong:
        stats["relabel"] = strong.stats()
    return {"task": task, "method": a.method, "tag": a.tag, "seed": seed,
            "config": {k: v for k, v in vars(a).items() if k not in ("task", "seeds")},
            "task_meta": meta, "density": dens, "labeler": stats,
            "rounds": rounds, "final": final, "runtime_s": round(time.time() - t0, 1)}


def default_tag(a):
    parts = [a.method]
    if a.density is not None:
        parts.append("density")
    if a.clean != "none":
        parts.append(f"clean{a.clean}")
    if a.expand > 0:
        parts.append("expand")
    if a.synthetic > 0:
        parts.append("synthetic")
    if a.loss != "ce":
        parts.append(a.loss)
    if a.labeler == "gold" and a.method not in FULL:
        parts.append("goldlabels")
    if a.model == "logreg":
        parts.append("logreg")
    return "_".join(parts)


def main():
    m = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m.add_argument("--task", nargs="+", required=True, help="task folder name(s) under data/tasks, or 'all' for the six main tasks")
    m.add_argument("--method", required=True, choices=list(SAMPLERS) + list(FULL))
    m.add_argument("--labeler", default="llm", choices=["llm", "gold"], help="who labels the sampled items")
    m.add_argument("--density", type=float, default=None, help="density-filter similarity threshold, e.g. 0.95")
    m.add_argument("--budget", type=int, default=1000, help="total labels per sampling run")
    m.add_argument("--batch", type=int, default=100, help="labels per round")
    m.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    m.add_argument("--clusters", type=int, default=20, help="number of LDA clusters (bandit arms)")
    m.add_argument("--eval_every", type=int, default=1, help="evaluate on the test set every k rounds (last round always)")
    # Part 5
    m.add_argument("--clean", default="none", choices=["none", "drop", "relabel"], help="confident-learning label cleaning")
    m.add_argument("--clean_min_per_class", type=int, default=5, help="skip cleaning until each class has this many labels")
    m.add_argument("--relabel_model", default="gpt-4o", help="stronger LLM for --clean relabel")
    m.add_argument("--relabel_price_in", type=float, default=2.50)
    m.add_argument("--relabel_price_out", type=float, default=10.0)
    m.add_argument("--expand", type=float, default=0.0, help="share of each batch for minority expansion, e.g. 0.25")
    m.add_argument("--synthetic", type=int, default=0, help="number of LLM-written example positives used as expansion seeds")
    # model
    m.add_argument("--model", default="bert", choices=["bert", "logreg"])
    m.add_argument("--bert_name", default="bert-base-uncased")
    m.add_argument("--epochs", type=int, default=3)
    m.add_argument("--max_len", type=int, default=256)
    m.add_argument("--bert_batch", type=int, default=16)
    m.add_argument("--encoder", default="all-MiniLM-L6-v2", help="sentence-transformers model for embeddings")
    # Part 6
    m.add_argument("--loss", default="ce", choices=LOSSES, help="BERT training loss")
    m.add_argument("--focal_gamma", type=float, default=2.0)
    m.add_argument("--focal_alpha", type=float, default=0.75, help="focal-loss weight of the positive class")
    m.add_argument("--asl_gamma_neg", type=float, default=4.0)
    m.add_argument("--asl_clip", type=float, default=0.05)
    m.add_argument("--supcon_weight", type=float, default=0.5)
    m.add_argument("--supcon_temp", type=float, default=0.1)
    # LLM
    m.add_argument("--llm_model", default="gpt-4o-mini")
    m.add_argument("--price_in", type=float, default=0.15, help="USD per 1M input tokens")
    m.add_argument("--price_out", type=float, default=0.60, help="USD per 1M output tokens")
    m.add_argument("--llm_cache", default="results/llm_cache")
    m.add_argument("--workers", type=int, default=8, help="parallel LLM requests")
    # hybrid sampler
    m.add_argument("--prior", type=float, default=3.0)
    m.add_argument("--w_ret", type=float, default=0.5)
    m.add_argument("--w_ent", type=float, default=0.5)
    m.add_argument("--quota", type=float, default=0.25)
    m.add_argument("--epsilon", type=float, default=0.1)
    m.add_argument("--reward", default="mixed", choices=["metric", "yield", "mixed"])
    # output
    m.add_argument("--tag", help="output folder name (default built from the options, e.g. hybrid_cleandrop_focal)")
    m.add_argument("--data", default="data/tasks")
    m.add_argument("--out", default="results")
    m.add_argument("--skip_existing", action="store_true")
    a = m.parse_args()

    if a.model == "logreg" and a.loss != "ce":
        m.error("--loss only applies to --model bert")
    if a.method in FULL and (a.expand > 0 or a.synthetic > 0):
        m.error("--expand / --synthetic only apply to sampling methods")
    if a.synthetic > 0 and a.labeler != "llm":
        m.error("--synthetic needs --labeler llm")
    a.tag = a.tag or default_tag(a)
    tasks = [data.task_name(*t) for t in data.TASKS] if a.task == ["all"] else a.task
    for task in tasks:
        if not os.path.exists(os.path.join(a.data, task, "meta.json")):
            raise SystemExit(f"task {task} not found in {a.data}; build it first with data.py")
        print(f"== {task} / {a.tag}", flush=True)
        prep = prepare(task, a)
        for seed in a.seeds:
            path = os.path.join(a.out, task, a.tag, f"seed{seed}.json")
            if a.skip_existing and os.path.exists(path):
                print(f"  seed {seed}: exists, skipped")
                continue
            print(f" seed {seed}", flush=True)
            res = run_one(task, seed, a, prep)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(res, f, indent=1)
            fin = res["final"]
            print(f"  -> F1 {fin['f1']:.3f}  PR-AUC {fin['pr_auc']:.3f}  labels {fin['labels']}"
                  f"  cost ${res['labeler']['cost_usd']:.4f}  saved {path}", flush=True)


if __name__ == "__main__":
    main()
