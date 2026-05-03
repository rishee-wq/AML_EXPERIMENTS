"""
EXP 12: Unsupervised Pattern Recognition and Cluster Analysis in 2D Data Using K-Means.

This script:
1. Creates a synthetic 2D dataset.
2. Runs K-Means clustering for multiple K values.
3. Uses WCSS (inertia) and elbow analysis to estimate optimal K.
4. Visualizes clustering behavior and centroid movement.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs


RANDOM_STATE = 42
N_SAMPLES = 300
N_FEATURES = 2
TRUE_CENTERS = 4
K_RANGE = range(1, 11)
K_COMPARE = [2, 3, 4, 5]

OUTPUT_DIR = Path("outputs_exp12")
OUTPUT_DIR.mkdir(exist_ok=True)


def generate_synthetic_data() -> np.ndarray:
    """Generate a reproducible synthetic 2D dataset."""
    blobs_output = make_blobs(
        n_samples=N_SAMPLES,
        centers=TRUE_CENTERS,
        n_features=N_FEATURES,
        cluster_std=1.2,
        random_state=RANDOM_STATE,
    )
    x = blobs_output[0]
    return x


def compute_wcss(x: np.ndarray, k_values: range) -> list[float]:
    """Compute WCSS (inertia) values across K."""
    wcss = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(x)
        wcss.append(model.inertia_)
    return wcss


def estimate_elbow_k(k_values: list[int], wcss: list[float]) -> int:
    """
    Estimate elbow K using maximum distance from the line joining first and last WCSS points.
    """
    x = np.array(k_values, dtype=float)
    y = np.array(wcss, dtype=float)

    p1 = np.array([x[0], y[0]])
    p2 = np.array([x[-1], y[-1]])

    line_vec = p2 - p1
    line_vec_norm = line_vec / np.linalg.norm(line_vec)

    distances = []
    for i in range(len(x)):
        p = np.array([x[i], y[i]])
        vec = p - p1
        projection_len = np.dot(vec, line_vec_norm)
        projection = p1 + projection_len * line_vec_norm
        distances.append(np.linalg.norm(p - projection))

    elbow_idx = int(np.argmax(distances))
    return int(k_values[elbow_idx])


def plot_raw_data(x: np.ndarray) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(x[:, 0], x[:, 1], s=35, c="#1f77b4", edgecolors="black", linewidths=0.3)
    plt.title("Synthetic 2D Dataset (Unlabeled)")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_raw_dataset.png", dpi=140)
    plt.close()


def plot_elbow(k_values: list[int], wcss: list[float], elbow_k: int) -> None:
    plt.figure(figsize=(8, 6))
    plt.plot(k_values, wcss, marker="o", color="#d62728")
    plt.axvline(elbow_k, color="#2ca02c", linestyle="--", label=f"Estimated Elbow K = {elbow_k}")
    plt.title("Elbow Method: K vs WCSS")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("WCSS (Inertia)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_elbow_wcss.png", dpi=140)
    plt.close()


def plot_k_comparison(x: np.ndarray, k_list: list[int]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for i, k in enumerate(k_list):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(x)
        centers = model.cluster_centers_

        axes[i].scatter(x[:, 0], x[:, 1], c=labels, cmap="tab10", s=28, alpha=0.9)
        axes[i].scatter(
            centers[:, 0],
            centers[:, 1],
            c="black",
            marker="X",
            s=180,
            label="Centroids",
        )
        axes[i].set_title(f"K = {k} | Iterations = {model.n_iter_}")
        axes[i].set_xlabel("Feature 1")
        axes[i].set_ylabel("Feature 2")
        axes[i].grid(alpha=0.2)
        axes[i].legend(loc="best")

    fig.suptitle("K-Means Cluster Formation for Different K", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_k_comparison.png", dpi=140)
    plt.close()


def plot_optimal_clustering(x: np.ndarray, optimal_k: int) -> dict[int, int]:
    model = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(x)
    centers = model.cluster_centers_

    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {int(c): int(n) for c, n in zip(unique, counts)}

    plt.figure(figsize=(8, 6))
    plt.scatter(x[:, 0], x[:, 1], c=labels, cmap="tab10", s=35, alpha=0.9)
    plt.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=220, label="Centroids")
    plt.title(f"Optimal K-Means Clustering (K = {optimal_k})")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_optimal_clustering.png", dpi=140)
    plt.close()

    print("\nOptimal model summary")
    print(f"- K: {optimal_k}")
    print(f"- Final WCSS: {model.inertia_:.2f}")
    print(f"- Iterations to converge: {model.n_iter_}")
    print("- Cluster sizes:")
    for cluster_id, size in cluster_sizes.items():
        print(f"  Cluster {cluster_id}: {size} points")

    return cluster_sizes


def main() -> None:
    x = generate_synthetic_data()
    k_values = list(K_RANGE)
    wcss = compute_wcss(x, K_RANGE)
    elbow_k = estimate_elbow_k(k_values, wcss)

    plot_raw_data(x)
    plot_elbow(k_values, wcss, elbow_k)
    plot_k_comparison(x, K_COMPARE)
    cluster_sizes = plot_optimal_clustering(x, elbow_k)

    print("EXP 12 completed.")
    print(f"Estimated optimal K from elbow analysis: {elbow_k}")
    print(f"Saved output plots in: {OUTPUT_DIR.resolve()}")
    print(f"Cluster distribution: {cluster_sizes}")


if __name__ == "__main__":
    main()
