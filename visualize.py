"""Plot and tabulate everything run.py wrote to results/.

Outputs (in results/figures/ by default):
  curve_f1.png, curve_pr_auc.png    test metric vs number of labels, one panel per task,
                                    mean +- std over seeds; llm_full / gold_full as dashed reference lines
  positives_found.png               gold positives found vs number of labels (sampling efficiency)
  *_part5.png, *_part6.png          the same plots for the Part 5 (cleaning, expansion) and Part 6 (loss)
                                    groups, next to the method they build on
  summary.csv, summary.md           final metrics per task and group (mean +- std over seeds)

Examples:
  python visualize.py
  python visualize.py --tags random lts hybrid hybrid_density llm_full gold_full
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data

# Fixed color per group (color follows the group, never its rank). Validated categorical slots 1-8.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
KNOWN = ["random", "lts", "hybrid", "hybrid_density"]
NAMES = {"random": "Random", "lts": "LTS", "hybrid": "Hybrid", "llm_full": "LLM-full", "gold_full": "Gold-full"}
WORDS = {"density": "density", "cleandrop": "clean (drop)", "cleanrelabel": "clean (relabel)", "expand": "expansion",
         "synthetic": "synthetic seeds", "focal": "focal loss", "asl": "asymmetric loss", "supcon": "contrastive loss"}
PART5, PART6 = {"cleandrop", "cleanrelabel", "expand", "synthetic"}, {"focal", "asl", "supcon"}
REF_STYLE = {"llm_full": ":", "gold_full": "--"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SUFFIXES = ("_goldlabels", "_logreg")


def base_tag(tag):
    for s in SUFFIXES:
        tag = tag.replace(s, "")
    return tag


def split_tag(tag):
    """'hybrid_cleandrop_focal_logreg' -> ('hybrid', ['cleandrop', 'focal'])"""
    b = base_tag(tag)
    for full in REF_STYLE:
        if b.startswith(full):
            return full, [p for p in b[len(full):].split("_") if p]
    method, *opts = b.split("_")
    return method, opts


def family(tag):
    method, opts = split_tag(tag)
    if method in REF_STYLE:
        return "ref"
    if PART6 & set(opts):
        return "part6"
    if PART5 & set(opts):
        return "part5"
    return "main"


def pretty(tag):
    method, opts = split_tag(tag)
    extra = [s.strip("_") for s in SUFFIXES if s in tag]
    return " + ".join([NAMES.get(method, method)] + [WORDS.get(o, o) for o in opts]) + (f" ({', '.join(extra)})" if extra else "")


def load(results):
    runs = []
    for path in sorted(glob.glob(f"{results}/*/*/seed*.json")):
        with open(path) as f:
            runs.append(json.load(f))
    if not runs:
        raise SystemExit(f"no results found under {results}/ (run run.py first)")
    rounds = pd.DataFrame([r | {"task": x["task"], "tag": x["tag"], "seed": x["seed"]} for x in runs for r in x["rounds"]])
    final = pd.DataFrame([x["final"] | {"task": x["task"], "tag": x["tag"], "seed": x["seed"],
                                        "requested": x["labeler"]["requested"], "cost_usd": x["labeler"]["cost_usd"],
                                        "runtime_s": x["runtime_s"]} for x in runs])
    return rounds, final


def task_order(tasks):
    main = [data.task_name(*t) for t in data.TASKS]
    return [t for t in main if t in tasks] + sorted(t for t in tasks if t not in main)


def colors_for(tags):
    """The four main groups keep slots 1-4 in every figure; other groups take slots 5-8 in order."""
    lines = [t for t in tags if family(t) != "ref"]
    pal, used = {}, set()
    for t in lines:
        if base_tag(t) in KNOWN:
            i = KNOWN.index(base_tag(t))
            pal[t] = (SLOTS[i], MARKERS[i])
            used.add(i)
    # new groups take slots 5-8 first, so they never borrow a main group's color while slots remain
    free = [i for i in range(4, 8) if i not in used] + [i for i in range(4) if i not in used] or list(range(8))
    for j, t in enumerate(t for t in lines if t not in pal):
        i = free[j % len(free)]
        pal[t] = (SLOTS[i], MARKERS[(i + j // len(free)) % 8])   # past 8 groups the marker still differs
    return pal


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def curves(rounds, final, y, ylabel, out, tags, refs=True):
    tasks = task_order(rounds.task.unique())
    cols = 3 if len(tasks) > 2 else len(tasks)
    rows = int(np.ceil(len(tasks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.3 * rows), squeeze=False, sharey=True)
    palette = colors_for(tags)
    handles = {}
    for ax, task in zip(axes.flat, tasks):
        style(ax)
        sub = rounds[(rounds.task == task) & rounds[y].notna()]
        for tag in [t for t in tags if t in set(sub.tag)]:
            b = base_tag(tag)
            if family(tag) == "ref":
                if not refs:
                    continue
                v = final[(final.task == task) & (final.tag == tag)][y].mean()
                h = ax.axhline(v, color=INK2, linestyle=REF_STYLE[split_tag(tag)[0]], linewidth=1.2)
                handles[pretty(tag)] = h
                continue
            c, mk = palette[tag]
            # round sizes differ by seed (clusters can be small), so align seeds on a common label grid
            grid = np.unique(sub[sub.tag == tag].labels)
            per_seed = [np.interp(grid, g.labels, g[y]) for _, g in sub[sub.tag == tag].groupby("seed")]
            mean, std = np.mean(per_seed, 0), np.std(per_seed, 0)
            (h,) = ax.plot(grid, mean, color=c, linewidth=2, marker=mk, markersize=4, markevery=max(1, len(grid) // 6))
            ax.fill_between(grid, mean - std, mean + std, color=c, alpha=0.15, linewidth=0)
            handles[pretty(tag)] = h
        ax.set_title(task, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("LLM labels requested", fontsize=9, color=INK2)
    for ax in axes.flat[len(tasks):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ncol = min(4, len(handles))
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=ncol, frameon=False, fontsize=9)
    legend_rows = int(np.ceil(len(handles) / ncol))
    fig.tight_layout(rect=(0, 0.035 + 0.035 * legend_rows, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"saved {out}")


def summary(final, out_dir, tags):
    g = final[final.tag.isin(tags)].groupby(["task", "tag"])
    agg = g.agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"), pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
                positives_found=("gold_positives_found", "mean"), labels=("requested", "mean"),
                label_acc=("label_accuracy", "mean"), train_label_acc=("train_label_accuracy", "mean"),
                cost_usd=("cost_usd", "mean"), runtime_s=("runtime_s", "mean"), seeds=("seed", "nunique")).reset_index()
    agg["train_label_acc"] = agg.train_label_acc.fillna(agg.label_acc)   # runs from before cleaning existed
    agg["task"] = pd.Categorical(agg.task, task_order(agg.task.unique()))
    agg["tag"] = pd.Categorical(agg.tag, [t for t in tags if t in set(agg.tag)])
    agg = agg.sort_values(["task", "tag"])
    agg.to_csv(f"{out_dir}/summary.csv", index=False)
    fmt = lambda m, s: f"{m:.3f}" + (f" ± {s:.3f}" if pd.notna(s) else "")
    table = pd.DataFrame({"Task": agg.task.astype(str), "Group": agg.tag.astype(str).map(pretty),
                          "F1": [fmt(m, s) for m, s in zip(agg.f1_mean, agg.f1_std)],
                          "PR-AUC": [fmt(m, s) for m, s in zip(agg.pr_auc_mean, agg.pr_auc_std)],
                          "Positives found": agg.positives_found.round(1), "LLM labels": agg.labels.astype(int),
                          "Label acc.": agg.label_acc.round(3), "Train-label acc.": agg.train_label_acc.round(3),
                          "Cost (USD)": agg.cost_usd.round(4), "Seeds": agg.seeds})
    md = table.to_markdown(index=False)
    with open(f"{out_dir}/summary.md", "w") as f:
        f.write(md + "\n")
    print(md)
    print(f"saved {out_dir}/summary.csv and summary.md")


def main():
    m = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m.add_argument("--results", default="results")
    m.add_argument("--out", default=None, help="figure folder (default: <results>/figures)")
    m.add_argument("--tags", nargs="+", help="groups to include, in legend order (default: all found)")
    a = m.parse_args()
    out = a.out or os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    rounds, final = load(a.results)
    found = list(dict.fromkeys(rounds.tag))
    order = KNOWN + list(REF_STYLE)
    tags = a.tags or sorted(found, key=lambda t: (order.index(base_tag(t)) if base_tag(t) in order else 50,
                                                  ["main", "part5", "part6", "ref"].index(family(t)), t))
    if a.tags:
        figures = {"": tags}
    else:   # main figure, plus one per part with the methods each variant builds on
        refs = [t for t in tags if family(t) == "ref"]
        figures = {"": [t for t in tags if family(t) == "main"] + refs}
        for part in ("part5", "part6"):
            variants = [t for t in tags if family(t) == part]
            if variants:
                bases = {"_".join([split_tag(t)[0]] + [o for o in split_tag(t)[1] if o not in PART5 | PART6])
                         + "".join(s for s in SUFFIXES if s in t) for t in variants}
                figures[f"_{part}"] = [t for t in tags if t in bases] + variants + refs
    for suffix, group in figures.items():
        curves(rounds, final, "f1", "Test F1 (positive class)", f"{out}/curve_f1{suffix}.png", group)
        curves(rounds, final, "pr_auc", "Test PR-AUC", f"{out}/curve_pr_auc{suffix}.png", group)
        curves(rounds, final, "gold_positives_found", "Gold positives found", f"{out}/positives_found{suffix}.png", group, refs=False)
    summary(final, out, tags)


if __name__ == "__main__":
    main()
