"""Run the project pipeline.

Examples (from the project folder):
    python run.py --store CA_1                       # full pipeline for the primary store
    python run.py --store TX_1                       # replication (Stage F)
    python run.py --store CA_1 --stages learning_curve   # fallback analysis
    python run.py --store CA_1 --fast                # quick trial run (not for final results)
    python run.py --store CA_1 --redo M2_ridge       # recompute one model, keep the others
    python run.py --config config_synthetic.yaml --fast  # smoke test on synthetic data
    python compare_stores.py                         # Stage F: compare CA_1 and TX_1 results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import load_config
from src.data import load_store_data, prepare_store_data
from src.utils import get_logger, save_json, set_seed, store_dirs

ALL_STAGES = ["prepare", "segment", "eda", "core", "controls", "moe", "evaluate"]
EXTRA_STAGES = ["learning_curve"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Data-driven segmentation for retail demand forecasting.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--store", default=None, help="Override the store in the config (e.g. CA_1, TX_1).")
    p.add_argument("--stages", default="all",
                   help="Comma-separated: " + ",".join(ALL_STAGES + EXTRA_STAGES) + " (default: all main stages).")
    p.add_argument("--fast", action="store_true", help="Quick settings for trial runs.")
    p.add_argument("--force", action="store_true", help="Recompute outputs that already exist.")
    p.add_argument("--redo", default="", help="Comma-separated model names to recompute, e.g. M2_ridge,MoE_soft.")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    stages = ALL_STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(ALL_STAGES + EXTRA_STAGES)
    if unknown:
        sys.exit(f"Unknown stage(s): {sorted(unknown)}")

    cfg = load_config(args.config, store=args.store, fast=args.fast)
    dirs = store_dirs(cfg)
    logger = get_logger(dirs["logs"] / "run.log")
    set_seed(cfg["seed"])
    save_json(cfg, dirs["logs"] / "config_used.json")
    logger.info("Store %s | stages: %s | fast=%s", cfg["store"], ",".join(stages), cfg["fast"])

    processed = Path(cfg["processed_dir"]) / f"{cfg['store']}.npz"
    if "prepare" in stages and (args.force or not processed.exists()):
        data = prepare_store_data(cfg, logger)
    else:
        data = load_store_data(cfg)
        logger.info("Loaded processed data: %d series.", data.n_series)

    from src.segmentation import load_clusters, run_segmentation
    clusters_path = dirs["segmentation"] / "clusters.csv"
    clusters = None
    if "segment" in stages and (args.force or not clusters_path.exists()):
        clusters = run_segmentation(data, cfg, dirs, logger)
    elif set(stages) - {"prepare", "segment"}:
        clusters = load_clusters(dirs)

    if "eda" in stages:
        from src.eda import run_eda
        run_eda(data, clusters, cfg, dirs, logger)

    model_stages = {"core", "controls", "moe", "learning_curve"} & set(stages)
    if model_stages:
        from src.experiments import Context, run_controls, run_core, run_moe
        from src.fc_features import build_panel
        panel = build_panel(data, cfg, logger)
        redo = [m.strip() for m in args.redo.split(",") if m.strip()]
        ctx = Context(cfg, data, panel, clusters, dirs, logger, force=args.force, redo=redo)
        if "core" in stages:
            run_core(ctx)
        if "controls" in stages:
            run_controls(ctx)
        if "moe" in stages:
            run_moe(ctx)
        if "learning_curve" in stages:
            from src.learning_curve import run_learning_curves
            run_learning_curves(ctx)

    if "evaluate" in stages:
        from src.evaluate import evaluate
        evaluate(cfg, data, clusters, dirs, logger)
        logger.info("Summary written to %s", dirs["root"] / "summary.md")
    logger.info("Done.")


if __name__ == "__main__":
    main()
