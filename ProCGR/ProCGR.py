import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
if __package__:
    from .injection import generate_batch, load_batch
else:
    from injection import generate_batch, load_batch
import argparse
from collections import Counter
import time
import os
import yaml

EPOCHS = 50


# Placeholder for Adam optimizer
def adam(params, grad, cache=None, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
    """Simple NumPy implementation of Adam optimizer."""
    if cache is None:
        m = np.zeros_like(params)
        v = np.zeros_like(params)
        t = 0
        cache = (m, v, t)
    
    m, v, t = cache
    t += 1
    
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * (grad ** 2)
    
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    
    params_update = params - lr * m_hat / (np.sqrt(v_hat) + epsilon)
    
    cache = (m, v, t)
    return params_update, cache

def generate_outliers(mat_file_path, a, b, c, *, seed=None):
    """Binary variant. Preserve the original argument order and column labels."""
    batch = generate_batch(mat_file_path, (a, c, b), seed=seed, binary=True)
    return list(batch['X'].ravel()), batch['Y']


def generate_multiview_outliers_py(mat_file_path, a, b, c, *, seed=None):
    """Legacy arguments a=attribute, b=class, c=mixed. Return X and flat labels."""
    batch = generate_batch(mat_file_path, (a, c, b), seed=seed)
    return list(batch['X'].ravel()), batch['Y'].ravel()


# --- ProCGR Core Algorithm ---
def calculate_laplacian(adj_matrix):
    """Calculates the normalized Laplacian L=I-D^{-1/2}(A+I)D^{-1/2} from an adjacency matrix."""
    N = adj_matrix.shape[0]
    I = np.eye(N)
    A_with_self_loops = adj_matrix + I  
    D_diag = np.sum(A_with_self_loops, axis=1)
    D_diag[D_diag == 0] = 1.0 
    D_inv_sqrt_diag = np.power(D_diag, -0.5)
    D_inv_sqrt = np.diag(D_inv_sqrt_diag)
    Anorm = D_inv_sqrt.dot(A_with_self_loops).dot(D_inv_sqrt) 
    L = I - Anorm 
    return L

def graph_filtering(X_v, k_filt, s, m):
    """Applies graph filtering (I - sL)^m X to feature matrix X_v."""
    N = X_v.shape[0]
    try:
        nn = NearestNeighbors(n_neighbors=k_filt + 1, algorithm='auto').fit(X_v)
        _, indices = nn.kneighbors(X_v)
        adj = np.zeros((N, N))
        for i in range(N):
             adj[i, indices[i, 1:]] = 1 
        adj = np.maximum(adj, adj.T) 
    except Exception as e:
         print(f"Error in KNN for filtering view: {e}")
         adj = np.eye(N) 

    L_v = calculate_laplacian(adj)
    H_v = X_v.copy() 
    filter_op = np.eye(N) - s * L_v
    for _ in range(m):
        H_v = filter_op.dot(H_v) 
    return H_v

def _contrastive_terms(graph, rows, cols, counts):
    """Return each row's summed contrastive loss and its gradient (Eqs. 5, 12).

    Each consistent pair appears once in (rows, cols). The diagonal is
    excluded from the softmax, even when a row has no positive neighbors.
    """
    logits = graph.copy()
    np.fill_diagonal(logits, -np.inf)
    logits -= logits.max(axis=1, keepdims=True)
    positive_logits = logits[rows, cols]
    np.exp(logits, out=logits)
    denominator = logits.sum(axis=1)
    loss = counts * np.log(denominator) - np.bincount(
        rows, weights=positive_logits, minlength=graph.shape[0]
    )
    # Every positive neighbor contributes one copy of the log denominator.
    # Reuse the softmax buffer. Empty neighborhoods have zero loss and gradient.
    grad = logits
    grad *= (counts / denominator)[:, None]
    grad[rows, cols] -= 1.0
    return loss, grad


def _view_weights(losses, gamma):
    """Minimize M_v * lambda_v + lambda_v**gamma over lambda_v > 0 (Eq. 14)."""
    if not np.isfinite(gamma) or gamma >= 0:
        raise ValueError("gamma must be finite and negative for Eq. (14)")
    if not np.all(np.isfinite(losses) & (losses > 0)):
        raise ValueError("Eq. (14) requires positive finite losses for every view")
    # There is no sum-to-one constraint in this objective.
    return (-losses / gamma) ** (1.0 / (gamma - 1.0))


def _minimum_votes(n_views, rho):
    """Smallest integer count whose share of views strictly exceeds rho."""
    if n_views < 1 or not np.isfinite(rho) or not 0 <= rho < 1:
        raise ValueError("Use at least one view and a finite rho in [0, 1).")
    # Comparing shares directly avoids rounding down an integer boundary
    # when, for example, 0.58 * 100 evaluates to 57.99999999999999.
    return next(c for c in range(1, n_views + 1) if c / n_views > rho)


def _consistent_neighbors(filtered_views, k, rho):
    """Apply Eq. (4) to directed kNN lists recomputed after graph filtering."""
    minimum = _minimum_votes(len(filtered_views), rho)
    lists = []
    for features in filtered_views:
        model = NearestNeighbors(n_neighbors=k).fit(features)
        # No query argument excludes the sample by index, even at tied distances.
        lists.append(model.kneighbors(return_distance=False))

    neighbors = []
    for per_view in zip(*lists):
        votes = Counter(j for indices in per_view for j in indices)
        neighbors.append({j for j, count in votes.items() if count >= minimum})
    return neighbors


def run_cmod(X_list, Y_outlier, V, N, k_contrast, alpha, gamma, beta, s, m,
             learning_rate=0.001, epochs=EPOCHS, rho=0.5):
    """Evaluate the fixed 50-epoch model once, using the final scores.

    The epochs argument is retained for callers that already pass 50.
    Return (final_auc, 50, final_scores, final_graph). Pass Y_outlier=None
    for unlabeled inference, in which case final_auc is None.
    """
    if epochs != EPOCHS:
        raise ValueError(f"ProCGR uses exactly {EPOCHS} epochs")
    scores, graph = _fit_and_score(
        X_list, V, N, k_contrast, alpha, gamma, beta, s, m, learning_rate, rho)
    auc = None
    if Y_outlier is not None:
        labels = np.asarray(Y_outlier).ravel()
        if labels.size != N or not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError("AUC requires one binary label per sample and both classes")
        auc = float(roc_auc_score(labels, scores))
    return auc, EPOCHS, scores, graph


def _fit_and_score(X_list, V, N, k_contrast, alpha, gamma, beta, s, m, learning_rate, rho):
    """Train without labels. The signed score uses beta * V (Eq. 8)."""
    if V != len(X_list) or any(x.shape[0] != N for x in X_list):
        raise ValueError("V and N must match the number of views and rows per view")
    if N < 2 or not 1 <= k_contrast < N:
        raise ValueError("Require at least two samples and 1 <= k_contrast < N")
    min_votes = _minimum_votes(V, rho)
    if not np.isfinite(gamma) or gamma >= 0:
        raise ValueError("gamma must be finite and negative for Eq. (14)")

    # --- Step 1: Graph Filtering ---
    print("Applying graph filtering...")
    start_time = time.time()
    H = [] 
    k_filter = k_contrast 
    for v in range(V):
        print(f"Filtering view {v+1}/{V}...")
        H_v = graph_filtering(X_list[v], k_filter, s, m)
        H.append(H_v)
    print(f"Graph filtering finished. Time: {time.time() - start_time:.2f}s")

    start_time = time.time()
    H_Ht = [Hv.dot(Hv.T) for Hv in H] 
    print(f"Precomputing H H^T finished. Time: {time.time() - start_time:.2f}s")

    # --- Step 2: Neighbor Identification ---
    print("Identifying neighbors for contrastive loss...")
    start_time = time.time()
    print(f"rho={rho:g}, requiring at least {min_votes} of {V} filtered views")
    consistent_neighbors_idx = _consistent_neighbors(H, k_contrast, rho)
    print(f"Identifying neighbors finished. Time: {time.time() - start_time:.2f}s")

    # --- Step 3: Initialization ---
    print("Initializing S and lambda_v...")
    S = np.zeros((N, N))
    lambda_v = np.ones(V)
    counts = np.array([len(js) for js in consistent_neighbors_idx], dtype=np.intp)
    rows = np.repeat(np.arange(N), counts)
    cols = np.fromiter((j for js in consistent_neighbors_idx for j in js), dtype=np.intp)
    _, grad_contrast = _contrastive_terms(S, rows, cols, counts)
    adam_cache = None

    # --- Step 4: Alternating Optimization ---
    print("Starting Alternating Optimization...")
    start_time_opt = time.time()
    for epoch in range(EPOCHS):
        epoch_start_time = time.time()
        
        # --- 4a) Update Consensus Graph S ---
        # The shared graph makes both sums linear in the view weights.
        # Combine the Gram matrices before the dense product in Eq. (11).
        gram = np.zeros_like(S)
        for weight, view_gram in zip(lambda_v, H_Ht):
            gram += weight * view_gram
        grad_S = 2.0 * (gram.dot(S) - gram)
        grad_S += alpha * lambda_v.sum() * grad_contrast
        np.fill_diagonal(grad_S, 0.0)

        S, adam_cache = adam(S, grad_S, adam_cache, lr=learning_rate)
        np.fill_diagonal(S, 0) 

        # --- 4b) Update View Weights lambda_v ---
        # The same consistent neighbors are used for all views. Compute the
        # updated loss once for both Eq. (14) and scoring, and cache its
        # gradient for the next graph update.
        total_mod_contrast_loss_i_current, grad_contrast = _contrastive_terms(
            S, rows, cols, counts
        )
        contrast_penalty = alpha * total_mod_contrast_loss_i_current.sum()
        M = np.empty(V)
        for v in range(V):
            loss_recon_v = np.linalg.norm(H[v].T - H[v].T.dot(S), 'fro') ** 2
            M[v] = loss_recon_v + contrast_penalty
        lambda_v = _view_weights(M, gamma)

        elapsed = time.time() - epoch_start_time
        print(f"Epoch {epoch + 1}/{EPOCHS} completed in {elapsed:.2f}s")

    print(f"Optimization finished in {time.time() - start_time_opt:.2f}s")

    # Eq. (6) uses column i of the final graph. The update already set diag(S) to zero.
    reconstructed = [S.T.dot(view) for view in H]
    scores = np.empty(N)
    for i in range(N):
        rec = sum(np.linalg.norm(h[i] - h_hat[i])**2
                  for h, h_hat in zip(H, reconstructed))
        scores[i] = rec + beta * V * total_mod_contrast_loss_i_current[i]
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite final outlier scores")
    return scores, S


# --- Main Execution Block ---
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Run the ProCGR demo.")
    parser.add_argument("--rho", type=float, help="Override the configured threshold in [0, 1).")
    parser.add_argument("--dataset", default="Handwritten", help="Key in config.yaml")
    parser.add_argument("--batch", help="Pre-generated MAT file with evaluation labels")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the standalone demo")
    args = parser.parse_args()
    dataname = args.dataset
    folder = os.path.dirname(os.path.abspath(__file__))
    stem = 'handwritten' if dataname == 'Handwritten' else dataname
    mat_file_path = os.path.join(folder, 'dataset', stem + '.mat')
    s, m, learning_rate = 0.5, 2, 0.001
    with open(os.path.join(folder, 'config.yaml')) as f:
        config_data = yaml.safe_load(f)
    k_contrast = config_data['{}'.format(dataname)]['k_contrast']
    alpha = config_data['{}'.format(dataname)]['alpha']
    gamma = config_data['{}'.format(dataname)]['gamma']
    beta = config_data['{}'.format(dataname)]['beta']
    rho = args.rho if args.rho is not None else config_data[dataname].get("rho", 0.5)
    if not 0 <= rho < 1:
        parser.error("rho must be in [0, 1)")
    
    print(f"Running ProCGR for {EPOCHS} epochs")

    if args.batch:
        X_outlier, Y_outlier = load_batch(args.batch)
    else:
        # Table 4 in paper order: attribute 2%, mixed 5%, class 8%.
        X_outlier, Y_outlier = generate_multiview_outliers_py(
            mat_file_path, a=.02, b=.08, c=.05, seed=args.seed)
    V, N = len(X_outlier), len(Y_outlier)
    print(f"Data ready: {N} instances, {V} views, {Y_outlier.sum()} outliers")

    final_auc, epoch, _, graph = run_cmod(
        X_outlier, Y_outlier, V, N, k_contrast, alpha, gamma, beta, s, m,
        learning_rate=learning_rate, rho=rho)
    print(f"AUC at epoch {epoch}: {final_auc:.6f}")
    print("Final consensus graph (first 5 rows and columns)")
    print(np.round(graph[:5, :5], 4))
