import os
import numpy as np
import matplotlib.pyplot as plt

from synthetic_mpmri import generate_synthetic_mpmri
from decompositions import truncated_svd, rpca_admm, hosvd


def rel_error(true: np.ndarray, approx: np.ndarray) -> float:
    return float(np.linalg.norm(true - approx) / (np.linalg.norm(true) + 1e-12))


def main():
    os.makedirs("outputs", exist_ok=True)
    data = generate_synthetic_mpmri(H=48, W=48, M=4, rank_bg=2, noise_std=0.05, seed=42)
    X = data["X"]
    bg = data["bg"]
    lesion = data["lesion"]
    H, W, M = X.shape

    X_mat = X.reshape(-1, M)

    L_svd_mat, _, _, _ = truncated_svd(X_mat, rank=2)
    L_svd = L_svd_mat.reshape(H, W, M)
    S_svd = X - L_svd

    L_rpca_mat, S_rpca_mat = rpca_admm(X_mat)
    L_rpca = L_rpca_mat.reshape(H, W, M)
    S_rpca = S_rpca_mat.reshape(H, W, M)

    _, _, X_hosvd = hosvd(X, ranks=(12, 12, 2))
    S_hosvd = X - X_hosvd

    print("SVD   rel err:", rel_error(X, L_svd + S_svd), "bg:", rel_error(bg, L_svd), "lesion:", rel_error(lesion, S_svd))
    print("RPCA  rel err:", rel_error(X, L_rpca + S_rpca), "bg:", rel_error(bg, L_rpca), "lesion:", rel_error(lesion, S_rpca))
    print("HOSVD rel err:", rel_error(X, X_hosvd), "bg:", rel_error(bg, X_hosvd), "lesion:", rel_error(lesion, S_hosvd))

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    ch = 0
    titles = [
        ("Volum observat X", X[:, :, ch]),
        ("Fundal real", bg[:, :, ch]),
        ("Leziune reala", lesion[:, :, ch]),
        ("RPCA: L", L_rpca[:, :, ch]),
        ("RPCA: S", S_rpca[:, :, ch]),
        ("HOSVD", X_hosvd[:, :, ch]),
    ]
    for ax, (title, img) in zip(axes.flat, titles):
        im = ax.imshow(img, cmap="viridis")
        ax.set_title(title)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("outputs/comparatie_separare.png", dpi=150)


if __name__ == "__main__":
    main()
