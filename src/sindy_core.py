import numpy as np

def stlsq(Theta, y, threshold=0.05, max_iter=20, normalize=True):
    n_terms = Theta.shape[1]
    norms = np.linalg.norm(Theta, axis=0) if normalize else np.ones(n_terms, dtype=np.float64)
    valid = norms > 0
    if not np.any(valid):
        return np.zeros(n_terms, dtype=np.float64)

    Theta_n = Theta[:, valid] / norms[valid]
    active = np.ones(Theta_n.shape[1], dtype=bool)
    xi_work = np.zeros(Theta_n.shape[1], dtype=np.float64)
    
    xi_work[active], *_ = np.linalg.lstsq(Theta_n[:, active], y, rcond=None)

    for step in range(max_iter):
        phys_weights = np.zeros_like(xi_work)
        phys_weights[active] = xi_work[active] / norms[valid][active]

        small_inds = np.abs(phys_weights) < threshold
        new_active = active & ~small_inds

        if np.array_equal(new_active, active):
            break

        if not np.any(new_active):
            xi_work[:] = 0.0
            break

        active = new_active
        xi_work[:] = 0.0

        xi_work[active], *_ = np.linalg.lstsq(Theta_n[:, active], y, rcond=None)

    xi = np.zeros(n_terms, dtype=np.float64)
    xi[valid] = xi_work / norms[valid]
    return xi

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res/ss_tot

def format_pde(lhs, xi, names, tol=1e-10):
    parts = [f"{c:+.4f}*{name}" for c, name in zip(xi, names) if abs(c) > tol]
    return f"{lhs} = " + (" ".join(parts) if parts else "0")