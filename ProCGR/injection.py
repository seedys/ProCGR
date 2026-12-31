"""Generate outliers once, then share the same MATLAB inputs across methods."""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import issparse


def counts(n, ratios):
    """Return integer counts in paper order (attribute, mixed, class)."""
    p = np.asarray(ratios, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or (p < 0).any() or p.sum() > 1 + 1e-12:
        raise ValueError("Provide three nonnegative fractions with sum at most one")
    targets = n * p
    total = int(np.floor(targets.sum() + .5))
    # Each pair contributes two samples. If there is no attribute group,
    # the total itself must be even. Break ties between even counts downward.
    if p[0] == 0:
        total = 2 * min(n // 2, int(np.ceil((targets.sum() - 1) / 2)))
    mixed, cls = (int(2 * np.ceil((x - 1) / 2)) for x in targets[1:])
    while mixed + cls > total:
        if mixed - targets[1] > cls - targets[2]:
            mixed -= 2
        else:
            cls -= 2
    if p[0] == 0 and mixed + cls < total:
        if targets[1] - mixed >= targets[2] - cls:
            mixed += 2
        else:
            cls += 2
    return total - mixed - cls, mixed, cls


def _views(mat, binary):
    if 'X' not in mat or 'Y' not in mat or mat['X'].dtype != object:
        raise ValueError("Expected a MATLAB cell array X and a class vector Y")
    if 'outlier_type' in mat:
        raise ValueError("Already injected. Read this batch with load_batch instead.")
    y = mat['Y'].ravel()
    if not y.size or not np.isfinite(y).all() or not mat['X'].size:
        raise ValueError("Expected finite classes and nonempty data")
    views = []
    for raw in mat['X'].ravel():
        x = np.asarray(raw.toarray() if issparse(raw) else raw, dtype=float)
        if x.ndim != 2 or x.shape[0] != len(y) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Expected a finite N x D matrix for each view")
        if binary:
            if not np.isin(x, [0, 1]).all():
                raise ValueError("Binary mode requires 0/1 features")
        else:
            span = np.ptp(x, axis=0)
            x = (x - x.min(axis=0)) / np.where(span == 0, 1, span)
        views.append(x)
    return views, y


def _pairs(order, y, needed):
    """Draw disjoint pairs, reserving enough different-class partners."""
    pool = list(order)
    freq = Counter(y[order])
    if needed > min(len(pool) // 2, len(pool) - max(freq.values(), default=0)):
        raise ValueError("Too few different-class partners for the requested proportions")
    while needed:
        # Any class at the feasibility bound must participate in this pair.
        required = {k for k, size in freq.items() if size == len(pool) - needed}
        i = pool.pop(0)
        required.discard(y[i])
        j = pool.pop(next(k for k, z in enumerate(pool)
                          if y[z] != y[i] and (not required or y[z] in required)))
        freq[y[i]] -= 1
        freq[y[j]] -= 1
        needed -= 1
        yield i, j


def generate_batch(path, ratios, *, seed=None, binary=False):
    """Use paper order. Partner indices are one-based, with zero for unpaired rows."""
    original, y = _views(loadmat(str(path)), binary)
    n, v = len(y), len(original)
    na, nm, nc = counts(n, ratios)
    if (nm or nc) and v < 2:
        raise ValueError("Paired outliers require at least two views")
    rng = np.random if seed is None else np.random.RandomState(seed)
    order = rng.permutation(n)
    # Keep the shuffled order, but reserve enough capacity for later pairs.
    pairs = (nm + nc) // 2
    pool = order[na:]
    if pairs and max(Counter(y[pool]).values()) > len(pool) - pairs:
        # A random attribute draw may otherwise use up rare classes.
        selected = list(_pairs(order, y, pairs))
        reserved = {i for pair in selected for i in pair}
        attr = [i for i in order if i not in reserved][:na]
    else:
        selected = _pairs(pool, y, pairs)
        attr = order[:na]

    x = [a.copy() for a in original]
    kind = np.zeros(n, dtype=np.uint8)
    partner = np.zeros(n, dtype=np.int32)
    swapped = np.zeros((n, v), dtype=bool)
    bounds = [a.mean() if binary else a.max(axis=0) for a in original]

    def noise(t, rows):
        values = rng.rand(rows, x[t].shape[1])
        return (values < bounds[t]).astype(float) if binary else values * bounds[t]

    for i in attr:
        for t in range(v):
            x[t][i] = noise(t, 1)[0]
        kind[i] = 1
    for p, (i, j) in enumerate(selected):
        mixed = p < nm // 2
        mask = np.zeros(v, dtype=bool)
        mask[rng.choice(v, v // 2, replace=False)] = True
        for t in range(v):
            if mask[t]:
                x[t][[i, j]] = original[t][[j, i]]
            elif mixed:
                x[t][[i, j]] = noise(t, 2)
        swapped[[i, j]] = mask
        partner[[i, j]] = [j + 1, i + 1]
        kind[[i, j]] = 2 if mixed else 3

    changed = np.logical_or.reduce([np.any(a != b, axis=1) for a, b in zip(x, original)])
    if not np.array_equal(changed, kind != 0):
        raise ValueError("Injection left a selected row unchanged. No batch was produced.")
    cells = np.empty((1, v), dtype=object)
    cells[0, :] = x
    return dict(X=cells, Y=changed.astype(int)[:, None], original_class=y[:, None],
                outlier_type=kind[:, None], partner=partner[:, None], swap_mask=swapped,
                ratios=np.array(ratios), counts=np.array([na, nm, nc]),
                seed=-1 if seed is None else seed, binary=int(binary))


def save_batch(path, batch):
    """Write once, without silently replacing an existing shared input."""
    with Path(path).open("xb") as f:
        savemat(f, batch)


def load_batch(path):
    """Return only the feature matrices and evaluation labels. No reinjection."""
    d = loadmat(str(path), variable_names=['X', 'Y', 'outlier_type'])
    y = d['Y'].ravel()
    if 'outlier_type' not in d or not np.array_equal(y, d['outlier_type'].ravel() != 0):
        raise ValueError("Expected injected data with matching binary labels")
    views = list(d['X'].ravel())
    if not views or any(a.ndim != 2 or a.shape[0] != y.size for a in views):
        raise ValueError("Invalid shared view dimensions")
    return views, y.astype(int)
