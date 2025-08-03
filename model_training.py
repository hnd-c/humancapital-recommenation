import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import BayesianGaussianMixture
import umap
import pickle
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_embeddings(parquet_path):
    print("📖 Loading embeddings...")
    df = pd.read_parquet(parquet_path)
    embeddings = np.stack(df['embedding'].values)
    print(f"✅ Loaded {embeddings.shape[0]} embeddings")
    return df, embeddings

def train_umap(embeddings, n_components=75, n_neighbors=15, min_dist=0.1):
    print(f"\n🧭 Training UMAP with {n_components} dimensions...")
    embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    umap_embedding = reducer.fit_transform(embeddings_norm)

    scaler = StandardScaler()
    umap_scaled = scaler.fit_transform(umap_embedding)

    print(f"✅ UMAP completed - shape: {umap_scaled.shape}")
    return umap_scaled, reducer, scaler

def train_bgmm(X, n_components=20):
    print(f"\n🔍 Training BGMM with {n_components} components...")
    bgmm = BayesianGaussianMixture(
        n_components=n_components,
        random_state=42,
        max_iter=200,
        n_init=3,
        reg_covar=1e-6,
        covariance_type='diag'
    )
    bgmm.fit(X)
    proba = bgmm.predict_proba(X)  # soft assignments
    labels = np.argmax(proba, axis=1)  # hard labels for summary
    print(f"✅ BGMM clustering completed - {len(np.unique(labels))} clusters found")
    return bgmm, labels, proba


def save_final_model(df, labels, proba, reducer, scaler, bgmm, umap_embedding, umap_scaled, save_dir="final_clustering_results"):
    print(f"\n💾 Saving model and results to '{save_dir}'...")
    os.makedirs(save_dir, exist_ok=True)

    # Add cluster labels and embeddings to dataframe
    df_clustered = df.copy()
    df_clustered['cluster'] = labels
    df_clustered['soft_cluster'] = list(proba)  # probability vector per question

    df_clustered['umap_embedding'] = list(umap_embedding)  # unscaled UMAP output
    df_clustered['umap_scaled'] = list(umap_scaled)        # scaled data used for BGMM

    output_path = f"{save_dir}/questions_clustered.parquet"
    df_clustered.to_parquet(output_path)
    print(f"✅ Clustered dataframe with UMAP + scaled embeddings saved: {output_path}")

    # Save model objects
    with open(f"{save_dir}/model.pkl", "wb") as f:
        pickle.dump({
            "bgmm_model": bgmm,
            "umap_reducer": reducer,
            "scaler": scaler
        }, f)
    print("✅ Models (UMAP + scaler + BGMM) saved")

    # Print summary
    cluster_stats = df_clustered['cluster'].value_counts(normalize=True).sort_index() * 100
    print("\n📊 Final Cluster Distribution (%):")
    print(cluster_stats.round(1).to_string())

    return df_clustered


def main():
    parquet_path = "questions_with_embeddings_indexed.parquet"

    df, embeddings = load_embeddings(parquet_path)
    umap_embedding, reducer, scaler = train_umap(embeddings, n_components=75)
    umap_scaled = scaler.transform(umap_embedding)
    bgmm, labels, proba = train_bgmm(umap_scaled, n_components=20)

    df_clustered = save_final_model(df, labels, proba, reducer, scaler, bgmm, umap_embedding, umap_scaled)

    return df_clustered


if __name__ == "__main__":
    df_clustered = main()
