"""Compare gamma and rho on the same injected samples for each seed."""
import argparse
import contextlib
import csv
import io
from itertools import product
from pathlib import Path
import sys

import numpy as np
import yaml

SOURCE = Path(__file__).resolve().parents[1] / "ProCGR"
sys.path.insert(0, str(SOURCE))
import ProCGR as model
from paper_batches import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Handwritten", help="Key in config.yaml")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--mat", type=Path, help="Override the clean dataset path")
    inputs.add_argument("--batches", type=Path, help="Root containing manifest.csv and inputs/")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--gamma", type=float, nargs="+", default=[-5, -4, -3, -2, -1])
    parser.add_argument("--rho", type=float, nargs="+",
                        help="One or more thresholds in [0, 1), default from config or 0.5")
    parser.add_argument("--epochs", type=int, choices=[model.EPOCHS], default=model.EPOCHS)
    parser.add_argument("--ratios", type=float, nargs=3, metavar=("ATTR", "MIXED", "CLASS"),
                        default=[.02, .05, .08])
    args = parser.parse_args()
    cfg = yaml.safe_load((SOURCE / "config.yaml").read_text())
    params = cfg.get(args.dataset, {})
    if not all(k in params for k in ("alpha", "beta", "k_contrast")):
        parser.error("Provide alpha, beta and k_contrast in the selected configuration.")
    stem = "handwritten" if args.dataset == "Handwritten" else args.dataset
    path = args.mat or SOURCE / "dataset" / (stem + ".mat")
    if not args.batches and not path.is_file():
        parser.error(f"Missing dataset {path}. Supply --mat with the correct path.")
    rhos = args.rho if args.rho is not None else [params.get("rho", 0.5)]
    if any(not 0 <= r < 1 for r in rhos):
        parser.error("rho must be in [0, 1)")
    if any(not np.isfinite(g) or g >= 0 for g in args.gamma):
        parser.error("Use finite negative gamma values.")
    if any(not 0 <= r <= 1 for r in args.ratios) or not 0 < sum(args.ratios) < 1:
        parser.error("Use nonnegative ratios with a sum strictly between zero and one.")

    if args.batches:
        with (args.batches / 'manifest.csv').open() as f:
            rows = [r for r in csv.DictReader(f) if r['dataset'] == args.dataset and
                    [int(d) / 100 for d in r['cfg']] == args.ratios]
        index = {int(r['seed']): r for r in rows}
        if len(index) != len(rows) or not set(args.seeds) <= index.keys():
            parser.error("Expected a unique batch for each selected dataset, ratio and seed.")

    writer = csv.writer(sys.stdout)
    writer.writerow(["dataset", "seed", "attribute", "mixed", "class", "alpha", "beta",
                     "k", "gamma", "rho", "min_votes", "epoch", "final_auc"])
    attr, mixed, cls = args.ratios
    for seed in args.seeds:
        if args.batches:
            row = index[seed]
            batch = args.batches / "inputs" / row['filename']
            if sha(batch) != row['file_sha256']:
                raise ValueError(f"Shared input changed: {batch}")
            x, y = model.load_batch(batch)
        else:
            x, y = model.generate_multiview_outliers_py(
                str(path), a=attr, b=cls, c=mixed, seed=seed)
        for gamma, rho in product(args.gamma, rhos):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                auc, epoch, _, _ = model.run_cmod(
                    x, y, len(x), len(y), k_contrast=params["k_contrast"],
                    alpha=params["alpha"], gamma=gamma, beta=params["beta"],
                    s=.5, m=2, learning_rate=.001, epochs=args.epochs, rho=rho,
                )
            if "Error" in output.getvalue():
                raise RuntimeError(output.getvalue())
            writer.writerow([args.dataset, seed, attr, mixed, cls, params["alpha"],
                             params["beta"], params["k_contrast"], gamma, rho, model._minimum_votes(len(x), rho), epoch, auc])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
