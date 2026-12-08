"""Stage F (proposal Section 3.2): compare the primary store with the replication store.

Run after both stores have been evaluated:
    python run.py --store CA_1
    python run.py --store TX_1
    python compare_stores.py                 # default: CA_1 vs TX_1
    python compare_stores.py --stores CA_1 TX_1 --config config.yaml
    python compare_stores.py --config config_synthetic.yaml --fast   # synthetic smoke test

Writes results/replication/: metrics and comparisons side by side, an agreement check for each
key comparison (same direction and same significance in both stores), LaTeX tables, a figure,
and summary.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.evaluate import MODEL_ORDER, _latex_table, _md_table

KEY_PAIRS = [
    ("M3_global", "M4_per_cluster"),
    ("M3_global", "M5_global_cluster_label"),
    ("M5_global_cluster_label", "M4_per_cluster"),
    ("M6_per_department", "M4_per_cluster"),
    ("M3_global", "M3_tweedie"),
    ("M3_tweedie", "M4_tweedie"),
    ("M3_tuned", "M4_tuned"),
    ("M3_q90", "M4_q90"),
    ("MoE_hard", "MoE_soft"),
    ("MoE_soft", "MoE_learned_gate"),
]


def _direction(row) -> str:
    if row["ci_high"] < 0:
        return "B better (significant)"
    if row["ci_low"] > 0:
        return "B worse (significant)"
    return "no significant difference"


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare results across stores (replication).")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--stores", nargs="+", default=["CA_1", "TX_1"])
    p.add_argument("--fast", action="store_true", help="Compare the --fast trial results instead.")
    args = p.parse_args(argv)

    cfg = load_config(args.config, fast=args.fast)
    results = Path(cfg["results_dir"])
    out = results / "replication"
    (out / "latex").mkdir(parents=True, exist_ok=True)

    metrics, comps, decisions = {}, {}, {}
    for store in args.stores:
        tables = results / store / "tables"
        if not (tables / "aggregate_metrics.csv").exists():
            raise SystemExit(f"No evaluated results for {store}. Run: python run.py --store {store}")
        agg = pd.read_csv(tables / "aggregate_metrics.csv")
        metrics[store] = agg[agg["origin"].astype(str) == "mean"].set_index("model")
        comps[store] = pd.read_csv(tables / "comparisons.csv")
        decisions[store] = json.loads((tables / "decision.json").read_text(encoding="utf-8"))

    # Metrics side by side, with each model's rank within its store
    models = [m for m in MODEL_ORDER if all(m in metrics[s].index for s in args.stores)]
    rows = []
    for m in models:
        row = {"model": m}
        for s in args.stores:
            col = "pinball_90" if metrics[s].loc[m, "kind"] == "q90" else "mase"
            row[f"{s}_{col}"] = float(metrics[s].loc[m, col])
            row[f"{s}_rmse"] = float(metrics[s].loc[m, "rmse"])
        rows.append(row)
    side = pd.DataFrame(rows)
    for s in args.stores:
        point = side[f"{s}_mase"].notna() if f"{s}_mase" in side else pd.Series(False, index=side.index)
        ranks = side.loc[point, f"{s}_mase"].rank().astype(int)
        side[f"{s}_rank"] = [str(ranks[i]) if i in ranks.index else "" for i in side.index]
    side.to_csv(out / "replication_metrics.csv", index=False)

    # Key comparisons: same direction and significance in every store?
    crow = []
    for a, b in KEY_PAIRS:
        entry = {"A": a, "B": b}
        dirs_seen = []
        for s in args.stores:
            c = comps[s]
            sel = c[(c["A"] == a) & (c["B"] == b) & (c["group"] == "all")]
            if not len(sel):
                break
            r = sel.iloc[0]
            entry[f"{s}_mean_diff"] = float(r["mean_diff"])
            entry[f"{s}_ci"] = f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
            entry[f"{s}_result"] = _direction(r)
            dirs_seen.append(_direction(r))
        else:
            entry["replicates"] = len(set(dirs_seen)) == 1
            crow.append(entry)
    comp_table = pd.DataFrame(crow)
    comp_table.to_csv(out / "replication_comparisons.csv", index=False)

    verdicts = {s: decisions[s].get("central", {}).get("verdict", "n/a") for s in args.stores}
    loss = {s: decisions[s].get("loss_function_check", {}).get("interpretation", "n/a") for s in args.stores}
    conc = {s: decisions[s].get("concentration", {}).get("interpretation", "n/a") for s in args.stores}

    # Figure: mean MASE per model, one bar per store
    point_models = [m for m in models if all(metrics[s].loc[m, "kind"] == "point" for s in args.stores)]
    width = 0.8 / len(args.stores)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, s in enumerate(args.stores):
        ax.bar(np.arange(len(point_models)) + i * width, [metrics[s].loc[m, "mase"] for m in point_models],
               width, label=s)
    ax.set_xticks(np.arange(len(point_models)) + 0.4 - width / 2, point_models, rotation=35, ha="right")
    ax.set(ylabel="mean MASE", title="Replication: accuracy by model in each store")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "replication_mase.png", dpi=150)
    plt.close(fig)

    _latex_table(side, out / "latex" / "replication_metrics.tex",
                 "Test accuracy by model in each store (mean over the three origins).", "tab:replication_metrics")
    if len(comp_table):
        keep = ["A", "B"] + [f"{s}_mean_diff" for s in args.stores] + ["replicates"]
        _latex_table(comp_table[keep].assign(replicates=comp_table["replicates"].map({True: "yes", False: "no"})),
                     out / "latex" / "replication_comparisons.tex",
                     "Key comparisons in each store (mean MASE difference, B minus A).", "tab:replication_comparisons")

    lines = [f"# Replication: {' vs '.join(args.stores)}", "", "## Central verdict per store", ""]
    lines += [f"- **{s}**: {verdicts[s]}" for s in args.stores]
    lines += ["", "## Where the gain comes from", ""] + [f"- **{s}**: {conc[s]}" for s in args.stores]
    lines += ["", "## Loss-function check", ""] + [f"- **{s}**: {loss[s]}" for s in args.stores]
    if len(comp_table):
        n_rep = int(comp_table["replicates"].sum())
        lines += ["", f"## Key comparisons ({n_rep} of {len(comp_table)} replicate)", "",
                  "A comparison replicates when it has the same direction and significance in every store.", "",
                  _md_table(comp_table)]
    lines += ["", "## Metrics side by side", "", _md_table(side)]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Replication summary written to {out / 'summary.md'}")


if __name__ == "__main__":
    main()
