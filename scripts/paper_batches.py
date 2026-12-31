"""Prepare common inputs for Tables 4-6, or evaluate ProCGR on a frozen manifest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
import yaml

SOURCE = Path(__file__).resolve().parents[1] / 'ProCGR'
sys.path.insert(0, str(SOURCE))
from injection import generate_batch, load_batch, save_batch


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(job):
    root, dataset, table, cfg, seed = job
    path = root / 'inputs' / f'{dataset}_{cfg}_{seed:02d}.mat'
    src = SOURCE / 'dataset' / ('handwritten.mat' if dataset == 'Handwritten' else dataset + '.mat')
    batch = generate_batch(src, [int(v) / 100 for v in cfg], seed=seed)
    save_batch(path, batch)
    # Verify all persisted arrays, including the information used to audit pairs.
    stored = loadmat(str(path))
    for key, value in batch.items():
        if key == 'X':
            if not all(np.array_equal(a, b) for a, b in zip(value.ravel(), stored[key].ravel(), strict=True)):
                raise ValueError(f'Feature round-trip failed in {path}')
        elif not np.array_equal(stored[key].ravel(), np.ravel(value)):
            raise ValueError(f'{key} round-trip failed in {path}')
    return dict(dataset=dataset, table=table, cfg=cfg, seed=seed, filename=path.name,
                n=batch['Y'].size, attr=batch['counts'][0], mixed=batch['counts'][1],
                cls=batch['counts'][2], source_sha256=sha(src), file_sha256=sha(path),
                generator_sha256=sha(SOURCE / 'injection.py'))


def evaluate(job):
    from ProCGR import EPOCHS, run_cmod
    root, out, row = job
    path = root / 'inputs' / row['filename']
    if sha(path) != row['file_sha256']:
        raise ValueError(f'Shared input changed: {path}')
    x, y = load_batch(path)
    params = yaml.safe_load((SOURCE / 'config.yaml').read_text())[row['dataset']]
    params.update(s=.5, m=2, learning_rate=.001, epochs=EPOCHS)
    prefix = out / path.stem
    with prefix.with_suffix('.log').open('x') as log, contextlib.redirect_stdout(log):
        auc, epoch, scores, graph = run_cmod(x, y, len(x), len(y), **params)
    if not np.isfinite(graph).all() or not np.isfinite(scores).all():
        raise ValueError(f'Nonfinite output: {path}')
    if epoch != EPOCHS or not np.isfinite(auc):
        raise ValueError(f'Invalid final evaluation: {path}')
    np.savez(prefix.with_suffix('.npz'), scores=scores, y=y)
    return dict(**row, **params, auc=auc, code_sha256=sha(SOURCE / 'ProCGR.py'),
                scores_sha256=sha(prefix.with_suffix('.npz')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'evaluate'])
    p.add_argument('root', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--out', type=Path, help='Optional new directory for evaluation outputs')
    args = p.parse_args()
    root = args.root
    manifest = root / 'manifest.csv'
    if args.action == 'prepare':
        (root / 'inputs').mkdir(parents=True, exist_ok=False)
        jobs = [(root, ds, table, cfg, seed) for table, cfg in enumerate(['258', '555', '852'], 4)
                for ds in ['Handwritten', 'Caltech101-7'] for seed in range(10)]
        func, target = prepare, manifest
    else:
        out = args.out or root / 'scores'
        with manifest.open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 60 or len({row['filename'] for row in rows}) != 60:
            raise ValueError('Expected all 60 pre-generated datasets')
        out.mkdir(parents=True, exist_ok=False)
        jobs = [(root, out, row) for row in rows]
        func, target = evaluate, out / 'results.csv'
    with ProcessPoolExecutor(max_workers=args.workers) as workers, target.open('x', newline='') as f:
        for i, row in enumerate(workers.map(func, jobs), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"{i}/{len(jobs)}", row['filename'], row.get('auc', ''), flush=True)


if __name__ == '__main__':
    main()
