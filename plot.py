import matplotlib.pyplot as plt
import umap
import pandas as pd
import numpy as np
import os
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Load data
df = pd.read_parquet("final_clustering_results/questions_clustered.parquet")
X_scaled = np.stack(df["umap_scaled"].values)
X_orig = np.stack(df["embedding"].values)
labels = df["cluster"].values

os.makedirs("final_clustering_results", exist_ok=True)

# 1. UMAP on scaled embeddings (used in BGMM)
umap_2d_scaled = umap.UMAP(n_components=2, random_state=42).fit_transform(X_scaled)
plt.figure(figsize=(12, 8))
scatter1 = plt.scatter(umap_2d_scaled[:, 0], umap_2d_scaled[:, 1], c=labels, cmap="tab20", s=10, alpha=0.8)
plt.title("UMAP 2D from Scaled Embeddings (used in BGMM)")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.colorbar(scatter1, label="Cluster ID")
plt.tight_layout()
plt.savefig("final_clustering_results/cluster_scaled_embeddings.png", dpi=300, bbox_inches='tight')
plt.close()
print("✅ Saved: cluster_scaled_embeddings.png")

# 2. UMAP on original embeddings
umap_2d_orig = umap.UMAP(n_components=2, random_state=42).fit_transform(X_orig)
plt.figure(figsize=(12, 8))
scatter2 = plt.scatter(umap_2d_orig[:, 0], umap_2d_orig[:, 1], c=labels, cmap="tab20", s=10, alpha=0.8)
plt.title("UMAP 2D from Original Embeddings")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.colorbar(scatter2, label="Cluster ID")
plt.tight_layout()
plt.savefig("final_clustering_results/cluster_original_embeddings_umap.png", dpi=300, bbox_inches='tight')
plt.close()
print("✅ Saved: cluster_original_embeddings_umap.png")

# 3. PCA on original embeddings
pca_2d = PCA(n_components=2).fit_transform(X_orig)
plt.figure(figsize=(12, 8))
scatter3 = plt.scatter(pca_2d[:, 0], pca_2d[:, 1], c=labels, cmap="tab20", s=10, alpha=0.8)
plt.title("PCA 2D from Original Embeddings")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(scatter3, label="Cluster ID")
plt.tight_layout()
plt.savefig("final_clustering_results/cluster_original_embeddings_pca.png", dpi=300, bbox_inches='tight')
plt.close()
print("✅ Saved: cluster_original_embeddings_pca.png")

# 4. t-SNE on original embeddings (can be slow)
tsne_2d = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000).fit_transform(X_orig)
plt.figure(figsize=(12, 8))
scatter4 = plt.scatter(tsne_2d[:, 0], tsne_2d[:, 1], c=labels, cmap="tab20", s=10, alpha=0.8)
plt.title("t-SNE 2D from Original Embeddings")
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")
plt.colorbar(scatter4, label="Cluster ID")
plt.tight_layout()
plt.savefig("final_clustering_results/cluster_original_embeddings_tsne.png", dpi=300, bbox_inches='tight')
plt.close()
print("✅ Saved: cluster_original_embeddings_tsne.png")
