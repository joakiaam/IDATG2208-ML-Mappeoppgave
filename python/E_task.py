"""E task: reproduce the ToaD accuracy-memory trade-off on California housing (Dataset 1).

Trains plain LightGBM and ToaD with the authors' LightGBM fork (CLI binary) on a
scaled-down grid, evaluates RMSE / R^2 on the held-out test split, computes model
memory for each layout, and compares against the authors' published results.

Run from anywhere (after python/data_preperation.py has written data/):
    uv run python python/E_task.py            # train (cached) + analyse
    uv run python python/E_task.py --force    # retrain every model

Memory definitions (identical to the paper / authors' evaluation code):
  * LightGBM ("naive") layout: 128 bits per internal node (feature, threshold,
    two child pointers, 32 bit each) + 32 bits per leaf value.  This is the
    `model_size` line the fork writes into every tree of the model file.
  * ToaD layout: bit-packed layout from Sec. 3.2, printed by the fork as
    "Calculated Memory consumption" (only when tinygbdt_forestsize > 0).
1 KB = 8 * 1024 bits.
"""
from __future__ import annotations

import argparse
import itertools
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent            # toad-project/
DATA = ROOT / "data"
FORK = Path(os.environ.get("TOAD_FORK", ROOT.parent / "LightGBM-ToaD"))
LGBM = FORK / "lightgbm"                                  # CLI binary built from the fork
TRAIN_CONF = FORK / "experiments" / "train.conf"          # authors' training config
AUTHORS_CSV = FORK / "experiments" / "results" / "california_housing" / "results.csv"

# Two training setups (see README in results/E):
#  * "paper": LightGBM defaults (num_leaves=31, min_data_in_leaf=20, lr=0.1). The authors'
#    published results.csv was produced like this - their HPC script passes a relative
#    `config=train.conf` that LightGBM silently ignores when the file is missing.
#  * "repo":  the authors' experiments/train.conf (num_leaves=255, min_data_in_leaf=10),
#    which is what runExperiments.sh / the README use. Only depth-8 trees differ.
SETUPS = {"paper": [], "repo": [f"config={TRAIN_CONF}"]}
SETUP = "paper"
MODELS = ROOT / "models" / "E" / SETUP
RESULTS = ROOT / "results" / "E" / SETUP

DATASET = "california_housing"
SEED = 42

# grid
# Scaled-down version of the paper's grid (paper: 1..1024 trees, depth 1..8,
# penalties 0 and 2^-10..2^15). All values below exist in the paper's grid.
TREES = [16, 32, 64, 128, 256]
DEPTHS = [2, 4, 8]
PENALTIES = [0.0, 2.0**-4, 2.0**0, 2.0**4, 2.0**8, 2.0**12]
FORESTSIZE = 6_400_000   # bits; same (non-binding) budget as the authors' runExperiments.sh

# Memory budgets for the trade-off curve (x-axis of the paper's Figure 4), in KB.
BUDGETS_KB = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]

# R^2 values read by eye from the California-housing panel of the paper's Figure 4
# (mean over 12 train/test splits, full grid). Precision roughly +-0.02.
FIG4_R2 = {
    "LightGBM":         [0.18, 0.29, 0.41, 0.52, 0.635, 0.72, 0.76, 0.795, 0.815, 0.83, 0.835, 0.835, 0.835, 0.835],
    "ToaD w/o penalty": [0.40, 0.52, 0.635, 0.72, 0.77, 0.80, 0.825, 0.84, 0.845, 0.85, 0.85, 0.85, 0.85, 0.85],
    "ToaD w/ penalty":  [0.41, 0.54, 0.665, 0.74, 0.775, 0.81, 0.83, 0.84, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
}

METHODS = ["LightGBM", "ToaD w/o penalty", "ToaD w/ penalty"]
COLORS = {"LightGBM": "#257de0", "ToaD w/o penalty": "#f47230", "ToaD w/ penalty": "#00b894"}
MARKERS = {"LightGBM": "o", "ToaD w/o penalty": "s", "ToaD w/ penalty": "^"}

BITS_RE = {
    "bits_bool_thres": r"Bits Bool Thresholds:\s*(\d+)",
    "bits_float_thres": r"Bits float thresholds:\s*(\d+)",
    "bits_tree_refs": r"Bits References inside Trees:\s*(\d+)",
    "bits_feat_thres_map": r"Bits Feature Threshold mapping:\s*(\d+)",
    "bits_leaves": r"Bits Feature float leaves:\s*(\d+)",
}


def kb(bits):
    return np.asarray(bits, dtype=float) / (8 * 1024)


def y_test() -> np.ndarray:
    return pd.read_csv(DATA / f"{DATASET}.test", header=None)[0].to_numpy()


# training
def run_name(trees, depth, fp, tp, toad):
    if not toad:
        return f"lgbm-tree{trees}-depth{depth}"
    return f"toad-tree{trees}-depth{depth}-fp{fp:g}-tp{tp:g}"


def train_one(trees, depth, fp, tp, toad, force=False) -> dict:
    name = run_name(trees, depth, fp, tp, toad)
    model, log, pred = (MODELS / f"{name}{ext}" for ext in (".txt", ".out", ".pred"))
    params = [
        *SETUPS[SETUP], "objective=regression", "metric=rmse",
        f"train_data={DATA / f'{DATASET}.train'}", f"valid_data={DATA / f'{DATASET}.test'}",
        f"num_trees={trees}", f"max_depth={depth}", f"seed={SEED}",
        "num_threads=1", "deterministic=true", f"output_model={model}",
    ]
    if toad:
        params += [f"tinygbdt_forestsize={FORESTSIZE}",
                   f"tinygbdt_penalty_feature={fp}", f"tinygbdt_penalty_split={tp}"]
    else:
        # train.conf sets tinygbdt_forestsize=500000, which silently keeps the ToaD
        # memory-restricted learner active and stops training at ~61 KB. 0 disables it
        # (and is LightGBM-ToaD's default, so plain LightGBM behaviour is guaranteed).
        params += ["tinygbdt_forestsize=0"]
    if force or not (model.exists() and log.exists() and pred.exists()):
        with open(log, "w") as fh:
            subprocess.run([str(LGBM), *params], stdout=fh, stderr=subprocess.STDOUT, check=True)
        subprocess.run([str(LGBM), "task=predict", f"data={DATA / f'{DATASET}.test'}",
                        f"input_model={model}", f"output_result={pred}", "num_threads=1"],
                       stdout=subprocess.DEVNULL, check=True)
    return parse_run(model, log, pred) | dict(
        method=("ToaD" if toad else "LightGBM"), max_trees=trees, max_depth=depth,
        penalty_feature=fp, penalty_threshold=tp)


def parse_run(model: Path, log: Path, pred: Path) -> dict:
    text = model.read_text()
    lgb_bits = sum(int(v) for v in re.findall(r"^model_size=(\d+)", text, re.M))
    n_leaves = sum(int(v) for v in re.findall(r"^num_leaves=\s*(\d+)", text, re.M))
    n_trees = len(re.findall(r"^Tree=\d+", text, re.M))
    feats = {int(f) for line in re.findall(r"^split_feature=(.*)$", text, re.M) for f in line.split()}

    out = log.read_text()
    row = {}
    for key, pat in BITS_RE.items():                 # last block = final ensemble
        hits = re.findall(pat, out)
        row[key] = int(hits[-1]) if hits else np.nan
    row["toad_bits"] = sum(row[k] for k in BITS_RE) if hits else np.nan
    log_rmse = re.findall(r"valid_1 rmse : ([0-9.eE+-]+)", out)

    y, yhat = y_test(), np.loadtxt(pred)
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))
    if log_rmse:   # sanity check: CLI prediction == training log metric
        assert abs(rmse - float(log_rmse[-1])) < 1e-4, (model, rmse, log_rmse[-1])
    return dict(n_trees=n_trees, n_leaves=n_leaves, n_features_used=len(feats), lgb_bits=lgb_bits, rmse=rmse,
                r2=float(r2_score(y, yhat)), **row)


def run_grid(force=False) -> pd.DataFrame:
    MODELS.mkdir(parents=True, exist_ok=True)
    jobs = [(t, d, 0.0, 0.0, False) for t in TREES for d in DEPTHS]
    jobs += [(t, d, fp, tp, True) for t in TREES for d in DEPTHS
             for fp, tp in itertools.product(PENALTIES, PENALTIES)]
    print(f"Training/evaluating {len(jobs)} models with {LGBM} ...")
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        rows = list(ex.map(lambda j: train_one(*j, force=force), jobs))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "grid_results.csv", index=False)
    return df


# analysis
def method_views(df, metric="rmse", lgb="lgb_bits", toad="toad_bits", p_f="penalty_feature",
                 p_t="penalty_threshold", lgb_rows=None):
    """Return {method: DataFrame[mem_bits, metric, ...]} for the three variants (as in plot.py)."""
    no_pen = df[(df[p_f] == 0) & (df[p_t] == 0)]
    lgb_rows = no_pen if lgb_rows is None else lgb_rows
    return {
        "LightGBM": lgb_rows.assign(mem_bits=lgb_rows[lgb]),
        "ToaD w/o penalty": no_pen.assign(mem_bits=no_pen[toad]),
        "ToaD w/ penalty": df.assign(mem_bits=df[toad]),
    }


def best_under_budget(view: pd.DataFrame, metric="rmse", lower_better=True) -> list:
    out = []
    for b in BUDGETS_KB:
        sub = view[kb(view.mem_bits) <= b]
        out.append(np.nan if sub.empty else (sub[metric].min() if lower_better else sub[metric].max()))
    return out


def pareto(view: pd.DataFrame, metric="rmse"):
    v = view.sort_values(["mem_bits", metric])
    keep, best = [], np.inf
    for _, r in v.iterrows():
        if r[metric] < best:
            keep.append(r)
            best = r[metric]
    return pd.DataFrame(keep)


def authors_results(var_y: float) -> pd.DataFrame:
    a = pd.read_csv(AUTHORS_CSV)
    a = a.rename(columns={"accuracy": "r2", "our_bits": "toad_bits", "max_trees": "max_trees_",
                          "tinygbdt_penalty_feature": "penalty_feature",
                          "tinygbdt_penalty_split": "penalty_threshold"})
    a["max_trees"] = a.pop("max_trees_").astype(int)
    a["max_depth"] = a["max_depth"].astype(int)
    # Same test split (train_test_split(test_size=0.2, random_state=42)) -> exact conversion.
    a["rmse"] = np.sqrt((1 - a["r2"]) * var_y)
    return a


def in_our_grid(a: pd.DataFrame) -> pd.DataFrame:
    pen = np.array(PENALTIES)
    close = lambda s: s.apply(lambda v: np.isclose(v, pen, rtol=1e-5).any())
    return a[a.max_trees.isin(TREES) & a.max_depth.isin(DEPTHS)
             & close(a.penalty_feature) & close(a.penalty_threshold)]


def compression_ratio(ours: dict) -> pd.DataFrame:
    """For each budget: memory LightGBM needs to match the best ToaD model's RMSE."""
    lgb, toad = ours["LightGBM"], ours["ToaD w/ penalty"]
    rows = []
    for b in BUDGETS_KB:
        sub = toad[kb(toad.mem_bits) <= b]
        if sub.empty:
            continue
        best = sub.loc[sub.rmse.idxmin()]
        match = lgb[lgb.rmse <= best.rmse + 1e-12]
        need = kb(match.mem_bits.min()) if not match.empty else np.nan
        rows.append(dict(budget_kb=b, toad_rmse=best.rmse, toad_kb=float(kb(best.mem_bits)),
                         toad_cfg=f"T={best.max_trees}, D={best.max_depth}, "
                                  f"fp={best.penalty_feature:g}, tp={best.penalty_threshold:g}",
                         lgbm_kb_needed=need, ratio=need / float(kb(best.mem_bits)),
                         # True if even the smallest LightGBM in the grid beats ToaD here, so
                         # the ratio is only an upper bound set by the grid, not a real result.
                         censored_by_grid=bool(np.isclose(need, float(kb(lgb.mem_bits.min()))))))
    return pd.DataFrame(rows)


# plots
def style(ax, xlabel, ylabel):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if v >= 0.25 else f"1/{1 / v:g}"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_tradeoff(ours, table, path):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    ax = axes[0]
    for m in METHODS:
        v = ours[m]
        ax.scatter(kb(v.mem_bits), v.rmse, s=14, alpha=0.25, color=COLORS[m], marker=MARKERS[m],
                   linewidths=0)
        p = pareto(v)
        ax.step(kb(p.mem_bits), p.rmse, where="post", color=COLORS[m], lw=2, label=m)
        ax.plot(kb(p.mem_bits), p.rmse, MARKERS[m], color=COLORS[m], ms=6, mec="white", mew=1)
    style(ax, "Model memory (KB, log scale)", "Test RMSE (100k USD)")
    ax.set_title("(a) Every model in the grid; lines = Pareto fronts", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, title="Method / memory layout", title_fontsize=9)
    ax.set_xticks([2.0**k for k in range(-8, 9, 2)])

    ax = axes[1]
    x = BUDGETS_KB
    for m in METHODS:
        ax.plot(x, table[f"paper Fig.4 | {m}"], ":", color=COLORS[m], lw=1.5, marker=MARKERS[m],
                ms=5, mfc="white")
        ax.plot(x, table[f"ours | {m}"], "-" + MARKERS[m], color=COLORS[m], lw=2, ms=7,
                mec="white", mew=1)
        ax.plot(x, table[f"authors same grid | {m}"], "x", color="#191919", ms=5, mew=1.1)
    style(ax, "Memory budget (KB, log scale)", "Best test RMSE within budget (100k USD)")
    ax.set_xticks(BUDGETS_KB[::2])
    ax.set_title("(b) Best model under a memory budget vs. the paper", loc="left", fontsize=11)
    method_h = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], lw=2, label=m) for m in METHODS]
    src_h = [Line2D([], [], color="#555555", lw=2, label="ours"),
             Line2D([], [], color="#191919", marker="x", lw=0, label="authors' results.csv (same grid)"),
             Line2D([], [], color="#555555", ls=":", marker="o", mfc="white", lw=1.5,
                    label="paper Fig. 4 (read by eye)")]
    leg = ax.legend(handles=method_h, frameon=False, fontsize=8.5, loc="upper right")
    ax.add_artist(leg)
    ax.legend(handles=src_h, frameon=False, fontsize=8.5, loc="lower left")
    axes[0].set_ylim(axes[1].get_ylim()[0], None)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_agreement(merged, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    ax = axes[0]
    ax.scatter(merged.r2_authors, merged.r2_ours, s=12, color=COLORS["ToaD w/ penalty"], alpha=0.6)
    lo = min(merged.r2_authors.min(), merged.r2_ours.min())
    ax.plot([lo, 0.9], [lo, 0.9], color="#9c9c9c", lw=1)
    ax.set_xlabel("Authors' R² (results.csv)")
    ax.set_ylabel("Our R²")
    ax.set_title("Test R², same configuration", loc="left", fontsize=11)
    ax = axes[1]
    ax.scatter(kb(merged.toad_bits_authors), kb(merged.toad_bits_ours), s=12,
               color=COLORS["ToaD w/ penalty"], alpha=0.6)
    lim = [kb(merged[["toad_bits_authors", "toad_bits_ours"]].min().min()),
           kb(merged[["toad_bits_authors", "toad_bits_ours"]].max().max())]
    ax.plot(lim, lim, color="#9c9c9c", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Authors' ToaD memory (KB)")
    ax.set_ylabel("Our ToaD memory (KB)")
    ax.set_title("ToaD memory, same configuration", loc="left", fontsize=11)
    for a in axes:
        a.grid(True, color="#e4e4e4")
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_penalty_grid(df, path, trees=256, depth=2):
    sub = df[(df.method == "ToaD") & (df.max_trees == trees) & (df.max_depth == depth)]
    labels = ["0" if p == 0 else f"$2^{{{int(np.log2(p))}}}$" for p in PENALTIES]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    for ax, col, title, cmap in [(axes[0], "toad_bits", "ToaD memory (KB)", "Blues"),
                                 (axes[1], "rmse", "Test RMSE", "Blues")]:
        piv = sub.pivot_table(index="penalty_feature", columns="penalty_threshold", values=col)
        vals = kb(piv.values) if col == "toad_bits" else piv.values
        im = ax.imshow(vals, origin="lower", cmap=cmap, aspect="auto")
        for (i, j), v in np.ndenumerate(vals):
            ax.text(j, i, f"{v:.1f}" if col == "toad_bits" else f"{v:.3f}", ha="center",
                    va="center", fontsize=7, color="white" if im.norm(v) > 0.55 else "#191919")
        ax.set_xticks(range(len(PENALTIES)), labels)
        ax.set_yticks(range(len(PENALTIES)), labels)
        ax.set_xlabel("Threshold penalty ξ")
        ax.set_ylabel("Feature penalty ι")
        ax.set_title(f"{title}, {trees} trees, depth {depth}", loc="left", fontsize=11)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="retrain models even if cached")
    ap.add_argument("--setup", choices=list(SETUPS), default="paper",
                    help="paper = LightGBM defaults as in the published runs (default); "
                         "repo = authors' train.conf")
    args = ap.parse_args()
    global SETUP, MODELS, RESULTS
    SETUP = args.setup
    MODELS = ROOT / "models" / "E" / SETUP
    RESULTS = ROOT / "results" / "E" / SETUP
    RESULTS.mkdir(parents=True, exist_ok=True)
    assert LGBM.exists(), f"LightGBM-ToaD binary not found at {LGBM} (build the fork first)"

    df = run_grid(force=args.force)
    var_y = float(np.var(y_test()))

    # sanity: plain LightGBM == ToaD with both penalties 0 (same trees, only the layout differs)
    lgb_rows = df[df.method == "LightGBM"].sort_values(["max_trees", "max_depth"])
    toad0 = df[(df.method == "ToaD") & (df.penalty_feature == 0) & (df.penalty_threshold == 0)] \
        .sort_values(["max_trees", "max_depth"])
    max_diff = np.abs(lgb_rows.rmse.to_numpy() - toad0.rmse.to_numpy()).max()
    print(f"max |RMSE(LightGBM) - RMSE(ToaD, penalties 0)| = {max_diff:.2e}")

    ours = method_views(df[df.method == "ToaD"], lgb_rows=lgb_rows)
    authors = authors_results(var_y)
    authors_same = method_views(in_our_grid(authors))
    authors_full = method_views(authors)

    table = pd.DataFrame({"budget_kb": BUDGETS_KB})
    for m in METHODS:
        table[f"ours | {m}"] = best_under_budget(ours[m])
        table[f"authors same grid | {m}"] = best_under_budget(authors_same[m])
        table[f"authors full grid | {m}"] = best_under_budget(authors_full[m])
        table[f"paper Fig.4 | {m}"] = np.sqrt((1 - np.array(FIG4_R2[m])) * var_y)
    table.to_csv(RESULTS / "best_rmse_per_budget.csv", index=False)

    ratio = compression_ratio(ours)
    ratio.to_csv(RESULTS / "compression_ratio.csv", index=False)

    # per-configuration agreement with the authors' published runs
    keys = ["max_trees", "max_depth", "penalty_feature", "penalty_threshold"]
    a = in_our_grid(authors).copy()
    a["penalty_feature"] = a.penalty_feature.apply(lambda v: min(PENALTIES, key=lambda p: abs(p - v)))
    a["penalty_threshold"] = a.penalty_threshold.apply(lambda v: min(PENALTIES, key=lambda p: abs(p - v)))
    merged = df[df.method == "ToaD"].merge(a[keys + ["r2", "rmse", "toad_bits", "lgb_bits"]],
                                           on=keys, suffixes=("_ours", "_authors"))
    merged.to_csv(RESULTS / "agreement_with_authors.csv", index=False)
    agree = pd.Series({
        "n_matched_configs": len(merged),
        "mean_abs_R2_diff": (merged.r2_ours - merged.r2_authors).abs().mean(),
        "max_abs_R2_diff": (merged.r2_ours - merged.r2_authors).abs().max(),
        "mean_abs_RMSE_diff": (merged.rmse_ours - merged.rmse_authors).abs().mean(),
        "median_rel_toad_bits_diff_%": 100 * ((merged.toad_bits_ours - merged.toad_bits_authors)
                                              / merged.toad_bits_authors).abs().median(),
        "frac_identical_lgb_bits": (merged.lgb_bits_ours == merged.lgb_bits_authors).mean(),
        "max_abs_RMSE_LightGBM_vs_ToaD0": max_diff,
    })
    agree.to_csv(RESULTS / "agreement_summary.csv", header=["value"])

    plot_tradeoff(ours, table, RESULTS / "fig_E_rmse_vs_memory.png")
    plot_agreement(merged, RESULTS / "fig_E_agreement_with_authors.png")
    plot_penalty_grid(df, RESULTS / "fig_E_penalty_grid.png")

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\nBest test RMSE under memory budget:")
    print(table.round(4).to_string(index=False))
    print("\nCompression ratio (LightGBM KB needed / ToaD KB) at equal RMSE:")
    print(ratio.round(3).to_string(index=False))
    print("\nAgreement with authors' results.csv:")
    print(agree.round(4).to_string())
    print(f"\nWrote results to {RESULTS}")


if __name__ == "__main__":
    main()
