"""Load raw datasets and build one-vs-rest triage tasks.

Each task folder (data/tasks/<name>/) holds:
  pool.csv   unlabeled pool the samplers draw from (text, gold)
  test.csv   held-out test set with human (gold) labels, kept at the natural rate
  meta.json  dataset, positive class, positive rates, description used in the LLM prompt

The test split is drawn BEFORE downsampling and is identical for every rate of the
same dataset/class, so results at the natural rate and at 1% are directly comparable.
Only the pool is downsampled.

Examples:
  python data.py --list --dataset r52
  python data.py --all
  python data.py --dataset webkb --label project --rate 0.01
"""
import os
import re
import glob
import html
import json
import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


def find(root, name):
    for data in glob.glob(f"{root}/**/*", recursive=True):
        if os.path.basename(data).lower() == name.lower():
            return data
    raise FileNotFoundError(f"{name} not found under {root}")


def clean(s):
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", " ", str(s), flags=re.S | re.I)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def load_r52(root):
    df = pd.concat([pd.read_csv(find(root, f"ModApte_{s}.csv")).assign(split=s) for s in ["train", "test"]], ignore_index=True)
    topics = df.topics.fillna("").str.findall(r"[a-z][\w.-]*")
    df = df[topics.str.len() == 1].assign(label=topics.str[0])
    both = set(df.label[df.split == "train"]) & set(df.label[df.split == "test"])
    df = df[df.label.isin(both)]
    df["text"] = df.text.astype(str).map(clean)
    return df[["text", "label", "split"]].reset_index(drop=True)


def load_webkb(root):
    # layout: <root>/webkb/<label>/<university>/<page>; the first block of each page is an HTTP header
    base = os.path.dirname(find(root, "course")) if not os.path.isdir(f"{root}/course") else root
    rows = []
    for path in sorted(glob.glob(f"{base}/*/*/*")):
        if os.path.isfile(path):
            label = path.split(os.sep)[-3]
            with open(path, errors="ignore") as f:
                rows.append((f.read(), label))
    df = pd.DataFrame(rows, columns=["text", "label"]).assign(split="all")
    df["text"] = df.text.str.split(r"\r?\n\s*\r?\n", n=1, regex=True).str[-1].map(clean).str[:6000]
    return df[df.text.str.len() > 0].reset_index(drop=True)


def load_emotions(root):
    return pd.concat([pd.read_csv(find(root, f), sep=";", header=None, names=["text", "label"], quoting=3)
                      .assign(split="test" if f == "test.txt" else "train")
                      for f in ["train.txt", "val.txt", "test.txt"]], ignore_index=True)


LOADERS = {"r52": load_r52, "webkb": load_webkb, "emotions": load_emotions}

# Natural-language predicate given to the LLM labeler for each positive class.
DESCRIPTIONS = {
    ("r52", "crude"): "The news article is mainly about crude oil, for example oil prices, oil production, OPEC, or oil exploration and drilling.",
    ("webkb", "project"): "The web page is the home page of a research project or research group (not a page about a single person, a course, or a department).",
    ("emotions", "surprise"): "The author of the text is expressing surprise, for example astonishment, amazement, or being shocked or caught off guard.",
}

# The six tasks of the main experiment: (dataset, positive class, pool positive rate or None for natural)
TASKS = [("r52", "crude", None), ("r52", "crude", 0.01),
         ("webkb", "project", None), ("webkb", "project", 0.05),
         ("emotions", "surprise", None), ("emotions", "surprise", 0.01)]


def task_name(dataset, label, rate):
    return f"{dataset}_{label}_" + ("nat" if rate is None else f"p{rate * 100:g}")


def downsample(pool, rate, seed):
    """Drop random positives until the pool's positive share equals `rate`."""
    pos, neg = pool[pool.gold == 1], pool[pool.gold == 0]
    keep = int(round(rate * len(neg) / (1 - rate)))
    if keep > len(pos):
        raise ValueError(f"rate {rate} needs {keep} positives but the pool has only {len(pos)}")
    pos = pos.sample(keep, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


def build_task(df, dataset, label, rate=None, seed=0, test_frac=0.2, out="data/tasks"):
    df = df.assign(gold=(df.label == label).astype(int)).drop_duplicates("text").reset_index(drop=True)
    pool, test = train_test_split(df, test_size=test_frac, stratify=df.gold, random_state=seed)
    pool, test = pool.reset_index(drop=True), test.reset_index(drop=True)
    natural = pool.gold.mean()
    if rate is not None:
        pool = downsample(pool, rate, seed)
    name = task_name(dataset, label, rate)
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    pool[["text", "gold", "label"]].to_csv(f"{d}/pool.csv", index=False)
    test[["text", "gold", "label"]].to_csv(f"{d}/test.csv", index=False)
    meta = {"name": name, "dataset": dataset, "positive": label, "rate": rate, "seed": seed,
            "natural_rate": round(float(natural), 4), "pool_rate": round(float(pool.gold.mean()), 4),
            "pool_size": len(pool), "pool_positives": int(pool.gold.sum()),
            "test_size": len(test), "test_positives": int(test.gold.sum()),
            "description": DESCRIPTIONS.get((dataset, label), f"The text belongs to the category '{label}'.")}
    with open(f"{d}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_task(name, root="data/tasks"):
    d = os.path.join(root, name)
    with open(f"{d}/meta.json") as f:
        meta = json.load(f)
    pool = pd.read_csv(f"{d}/pool.csv", keep_default_na=False)
    test = pd.read_csv(f"{d}/test.csv", keep_default_na=False)
    return pool, test, meta


if __name__ == "__main__":
    m = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m.add_argument("--dataset", choices=list(LOADERS))
    m.add_argument("--label", help="positive class, e.g. crude / project / surprise")
    m.add_argument("--rate", type=float, default=None, help="pool positive rate after downsampling, e.g. 0.01 (default: natural)")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--test_frac", type=float, default=0.2)
    m.add_argument("--out", default="data/tasks")
    m.add_argument("--raw_dir", help="override (default: data/raw/<dataset>)")
    m.add_argument("--all", action="store_true", help="build the six tasks of the main experiment")
    m.add_argument("--list", action="store_true", help="print class frequencies and exit")
    a = m.parse_args()

    jobs = TASKS if a.all else [(a.dataset, a.label, a.rate)]
    cache = {}
    for dataset, label, rate in jobs:
        if dataset is None:
            m.error("--dataset is required (or use --all)")
        if dataset not in cache:
            cache[dataset] = LOADERS[dataset](a.raw_dir or f"data/raw/{dataset}")
        df = cache[dataset]
        if a.list:
            vc = df.label.value_counts()
            print(pd.DataFrame({"count": vc, "share": (vc / len(df)).round(4)}).to_string())
            break
        if label is None:
            m.error("--label is required (use --list to see classes)")
        meta = build_task(df, dataset, label, rate, a.seed, a.test_frac, a.out)
        print(f"{meta['name']:<24} pool {meta['pool_size']:>6} ({meta['pool_positives']} pos, {meta['pool_rate']:.2%})"
              f"  test {meta['test_size']:>5} ({meta['test_positives']} pos)")
