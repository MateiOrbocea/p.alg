import numpy as np


def truncated_svd(X: np.ndarray, rank: int):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    U_k = U[:, :rank]
    s_k = s[:rank]
    Vt_k = Vt[:rank, :]
    L = (U_k * s_k) @ Vt_k
    return L, U_k, s_k, Vt_k


def svt(X: np.ndarray, tau: float):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s_thresh = np.maximum(s - tau, 0.0)
    return (U * s_thresh) @ Vt, s_thresh


def soft_threshold(X: np.ndarray, thresh: float):
    return np.sign(X) * np.maximum(np.abs(X) - thresh, 0.0)


def rpca_admm(
    X: np.ndarray,
    lam: float = None,
    mu: float = None,
    max_iter: int = 250,
    tol: float = 1e-7,
):
    m, n = X.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))
    norm_X = np.linalg.norm(X, ord="fro") + 1e-12
    if mu is None:
        mu = (m * n) / (4.0 * np.linalg.norm(X, ord=2) + 1e-12)

    L = np.zeros_like(X, dtype=float)
    S = np.zeros_like(X, dtype=float)
    Y = np.zeros_like(X, dtype=float)

    for _ in range(max_iter):
        L_prev, S_prev = L, S
        L, _ = svt(X - S + (1.0 / mu) * Y, 1.0 / mu)
        S = soft_threshold(X - L + (1.0 / mu) * Y, lam / mu)
        R = X - L - S
        Y = Y + mu * R

        rel_err = np.linalg.norm(R, ord="fro") / norm_X
        step = np.linalg.norm(L - L_prev, ord="fro") + np.linalg.norm(S - S_prev, ord="fro")
        if rel_err < tol and step < tol * norm_X:
            break

    return L, S


def unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    return np.reshape(np.moveaxis(tensor, mode, 0), (tensor.shape[mode], -1))


def fold(matrix: np.ndarray, mode: int, shape: tuple) -> np.ndarray:
    moved_shape = (shape[mode],) + tuple(s for i, s in enumerate(shape) if i != mode)
    return np.moveaxis(np.reshape(matrix, moved_shape), 0, mode)


def hosvd(tensor: np.ndarray, ranks: tuple):
    factors = []
    for mode, r in enumerate(ranks):
        U, _, _ = np.linalg.svd(unfold(tensor, mode), full_matrices=False)
        factors.append(U[:, :r])

    core = tensor
    for mode, U in enumerate(factors):
        mat = U.T @ unfold(core, mode)
        new_shape = tuple(
            factors[i].shape[1] if i == mode else core.shape[i] for i in range(core.ndim)
        )
        core = fold(mat, mode, new_shape)

    approx = core
    for mode, U in enumerate(factors):
        mat = U @ unfold(approx, mode)
        new_shape = tuple(
            U.shape[0] if i == mode else approx.shape[i] for i in range(approx.ndim)
        )
        approx = fold(mat, mode, new_shape)

    return core, factors, approx
