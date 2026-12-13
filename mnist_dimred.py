"""MNIST - redukcia dimenzionality (PCA, t-SNE) a kNN klasifikacia."""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier

RANDOM_STATE = 42
N_SAMPLES = 10_000
TEST_SIZE = 0.2
K_VALUES = list(range(1, 32, 2))  # 1, 3, ..., 31
PCA_DIMS = [784, 400, 200, 100, 50, 30, 20, 15, 10, 5, 3, 2, 1]

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def load_data():
    """Nacita MNIST, normalizuje na 0-1 a vyberie stratifikovanu podmnozinu."""
    X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
    X = X.astype(np.float32) / 255.0
    y = y.astype(int)
    X, _, y, _ = train_test_split(
        X, y, train_size=N_SAMPLES, stratify=y, random_state=RANDOM_STATE
    )
    return X, y


def best_knn(X_train, y_train, X_test, y_test):
    """GridSearch (5-fold CV) cez k, vrati najlepsie k, CV krivku a presnost na teste."""
    grid = GridSearchCV(
        KNeighborsClassifier(),
        {"n_neighbors": K_VALUES},
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    k = grid.best_params_["n_neighbors"]
    test_acc = grid.score(X_test, y_test)
    cv_curve = grid.cv_results_["mean_test_score"].tolist()
    return k, cv_curve, test_acc


def scatter_2d(ax, Z, y, title):
    palette = sns.color_palette("tab10", 10)
    for digit in range(10):
        m = y == digit
        ax.scatter(Z[m, 0], Z[m, 1], s=3, alpha=0.6, color=palette[digit], label=str(digit))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    results = {}

    # --- 1. Data -------------------------------------------------------------
    t0 = time.time()
    X, y = load_data()
    print(f"Data: X={X.shape}, triedy={np.bincount(y).tolist()} ({time.time() - t0:.1f}s)")
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_test = X[idx_train], X[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    # --- 2. Vizualizacia 2D --------------------------------------------------
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    Z_pca = pca2.fit_transform(X)
    ev2 = pca2.explained_variance_ratio_
    print(f"PCA 2D: vysvetleny rozptyl = {ev2.sum():.3f} ({ev2[0]:.3f} + {ev2[1]:.3f})")

    t0 = time.time()
    X_pca50 = PCA(n_components=50, random_state=RANDOM_STATE).fit_transform(X)
    Z_tsne = TSNE(
        n_components=2, perplexity=30, init="pca", random_state=RANDOM_STATE
    ).fit_transform(X_pca50)
    tsne_time = time.time() - t0
    print(f"t-SNE 2D: {tsne_time:.1f}s")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    scatter_2d(axes[0], Z_pca, y, f"PCA (2D) – vysvetlený rozptyl {ev2.sum():.1%}")
    scatter_2d(axes[1], Z_tsne, y, "t-SNE (2D)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", markerscale=5, title="Číslica")
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    fig.savefig(OUT / "viz_2d.png", dpi=150)
    plt.close(fig)

    # --- 3. kNN: original vs PCA 2D vs t-SNE 2D ------------------------------
    # PCA sa fituje len na train datach
    pca2_tr = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_train)
    datasets = {
        "Original (784D)": (X_train, X_test),
        "PCA (2D)": (pca2_tr.transform(X_train), pca2_tr.transform(X_test)),
        # t-SNE nema transform() -> embedding celej podmnoziny, potom rovnaky split
        "t-SNE (2D)": (Z_tsne[idx_train], Z_tsne[idx_test]),
    }
    knn_results = {}
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (Xtr, Xte) in datasets.items():
        t0 = time.time()
        k, curve, acc = best_knn(Xtr, y_train, Xte, y_test)
        knn_results[name] = {"best_k": k, "test_acc": acc, "cv_curve": curve}
        print(f"kNN {name:16s}: best k={k:2d}, test acc={acc:.4f} ({time.time() - t0:.1f}s)")
        ax.plot(K_VALUES, curve, marker="o", label=name)
    ax.set_xlabel("k")
    ax.set_ylabel("Presnosť (5-fold CV)")
    ax.set_title("kNN – presnosť v závislosti od k")
    ax.set_xticks(K_VALUES)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "knn_k.png", dpi=150)
    plt.close(fig)
    results["knn"] = knn_results

    # --- 4. Presnost vs. pocet dimenzii (PCA) --------------------------------
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    sweep = []
    for d in PCA_DIMS:
        t0 = time.time()
        if d == 784:
            Xtr, Xte = X_train, X_test
        else:
            p = PCA(n_components=d, random_state=RANDOM_STATE).fit(X_train)
            Xtr, Xte = p.transform(X_train), p.transform(X_test)
        k, _, acc = best_knn(Xtr, y_train, Xte, y_test)
        var = 1.0 if d == 784 else float(cum_var[d - 1])
        sweep.append({"dims": d, "best_k": k, "test_acc": acc, "explained_var": var})
        print(f"PCA {d:3d}D: k={k:2d}, acc={acc:.4f}, var={var:.3f} ({time.time() - t0:.1f}s)")
    results["pca_sweep"] = sweep

    dims = [s["dims"] for s in sweep]
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(dims, [s["test_acc"] for s in sweep], marker="o", color="C0", label="Presnosť kNN")
    for s in sweep:
        ax1.annotate(f"k={s['best_k']}", (s["dims"], s["test_acc"]),
                     textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    ax1.set_xscale("log")
    ax1.set_xlabel("Počet dimenzií po PCA (log)")
    ax1.set_ylabel("Presnosť kNN (test)", color="C0")
    ax2 = ax1.twinx()
    ax2.plot(dims, [s["explained_var"] for s in sweep], marker="s", ls="--", color="C1",
             label="Kumulatívny vysvetlený rozptyl")
    ax2.set_ylabel("Vysvetlený rozptyl", color="C1")
    ax2.grid(False)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right")
    ax1.set_title("kNN (optimálne k) vs. počet dimenzií po PCA")
    fig.tight_layout()
    fig.savefig(OUT / "pca_dims.png", dpi=150)
    plt.close(fig)

    results["meta"] = {
        "n_samples": N_SAMPLES,
        "test_size": TEST_SIZE,
        "k_values": K_VALUES,
        "pca2_explained_var": ev2.tolist(),
        "tsne_time_s": tsne_time,
        "dims_for_90_var": int(np.searchsorted(cum_var, 0.90) + 1),
        "dims_for_95_var": int(np.searchsorted(cum_var, 0.95) + 1),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nVystupy ulozene do {OUT}")


if __name__ == "__main__":
    main()
