from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

# 1. Create 300 points with make_blobs(centers=4, random_state=7)
X_blobs, _ = make_blobs(
    n_samples=300, centers=4, cluster_std=0.60, random_state=7
)

# 2. Run K-Means for k = 2 to 8 and compute inertia + silhouette score
k_values = list(range(2, 9))
inertias = []
sil_scores = []

for k in k_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_blobs)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_blobs, labels))

metrics_df = pd.DataFrame({
    "k": k_values,
    "inertia": [round(x, 2) for x in inertias],
    "silhouette_score": [round(s, 4) for s in sil_scores],
})

print("=== K-Means Metrics for k = 2 to 8 ===")
print(metrics_df.to_string(index=False))

best_idx = int(np.argmax(sil_scores))
best_k = k_values[best_idx]
best_sil = sil_scores[best_idx]

print(f"\nBest k by silhouette: {best_k} (score about {best_sil:.2f})")

out_dir = Path(__file__).resolve().parent
elbow_sil_path = out_dir / "week2_kmeans_elbow_silhouette.png"

# Plot elbow curve (inertia) and silhouette score
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(k_values, inertias, marker="o", linewidth=2)
axes[0].set_title("Elbow Curve (Inertia vs. k)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].set_xticks(k_values)
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].plot(k_values, sil_scores, marker="s", linewidth=2)
axes[1].axvline(best_k, linestyle="--", label=f"Best k = {best_k}")
axes[1].set_title("Silhouette Score vs. k")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(k_values)
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend()

plt.tight_layout()
plt.savefig(elbow_sil_path, dpi=150)
plt.close()

# 3. Fit final K-Means with best_k and plot clusters with centroids
final_km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
blob_labels = final_km.fit_predict(X_blobs)
centroids = final_km.cluster_centers_

blobs_plot_path = out_dir / "week2_kmeans_blobs_clusters.png"

plt.figure(figsize=(8, 5.5))
plt.scatter(
    X_blobs[:, 0],
    X_blobs[:, 1],
    c=blob_labels,
    cmap="tab10",
    s=35,
    alpha=0.85,
)
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    c="black",
    marker="X",
    s=180,
    label="Centroids",
)
plt.title(f"Final K-Means Clusters (k={best_k}) with Centroids")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(blobs_plot_path, dpi=150)
plt.close()

# 4. Apply K-Means to Mall Customers style data (annual income, spending score)
rng = np.random.default_rng(42)
segment_specs = [
    (25, 20, 6),   # Low income, low spending
    (25, 80, 6),   # Low income, high spending
    (55, 50, 7),   # Average income, average spending
    (85, 20, 6),   # High income, low spending
    (85, 82, 6),   # High income, high spending
]

mall_rows = []
for inc_mean, spend_mean, std in segment_specs:
    n_pts = 40
    incomes = np.clip(rng.normal(inc_mean, std, n_pts), 15, 130)
    spending = np.clip(rng.normal(spend_mean, std, n_pts), 1, 99)
    for inc, spd in zip(incomes, spending):
        mall_rows.append({"annual_income": inc, "spending_score": spd})

mall_df = pd.DataFrame(mall_rows)
mall_km = KMeans(n_clusters=5, n_init=10, random_state=42)
mall_df["cluster"] = mall_km.fit_predict(
    mall_df[["annual_income", "spending_score"]]
)

mall_plot_path = out_dir / "week2_kmeans_mall_segments.png"

plt.figure(figsize=(8, 5.5))
for cid in sorted(mall_df["cluster"].unique()):
    sub = mall_df[mall_df["cluster"] == cid]
    plt.scatter(
        sub["annual_income"],
        sub["spending_score"],
        s=35,
        alpha=0.85,
        label=f"Cluster {cid}",
    )

mall_centers = mall_km.cluster_centers_
plt.scatter(
    mall_centers[:, 0],
    mall_centers[:, 1],
    c="black",
    marker="X",
    s=180,
    label="Centroids",
)
plt.title("Mall Customers Segmentation (K-Means, k=5)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(mall_plot_path, dpi=150)
plt.close()

print("\n=== Mall Customers Segment Descriptions (One Line Each) ===")
for cid in sorted(mall_df["cluster"].unique()):
    sub = mall_df[mall_df["cluster"] == cid]
    mean_inc = sub["annual_income"].mean()
    mean_spd = sub["spending_score"].mean()

    inc_level = (
        "Low income"
        if mean_inc < 40
        else ("High income" if mean_inc > 70 else "Average income")
    )
    spd_level = (
        "low spending"
        if mean_spd < 40
        else ("high spending" if mean_spd > 65 else "moderate spending")
    )

    print(
        f"Cluster {cid} (avg income: {mean_inc:.1f}k, avg spending: {mean_spd:.1f}): "
        f"{inc_level} customers with {spd_level} behavior."
    )

print(f"\nSaved elbow & silhouette plot to: {elbow_sil_path}")
print(f"Saved blobs clusters plot to: {blobs_plot_path}")
print(f"Saved Mall Customers segments plot to: {mall_plot_path}")