import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import BayesianGaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
import umap
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_embeddings(parquet_path):
    """Load parquet file and extract embeddings"""
    print("📖 Loading data...")
    df = pd.read_parquet(parquet_path)

    # Extract embeddings (assuming they're stored as arrays/lists)
    embeddings = np.stack(df['embedding'].values)
    print(f"✅ Loaded {embeddings.shape[0]} embeddings with {embeddings.shape[1]} dimensions")

    return df, embeddings

def test_umap_dimensions(embeddings, umap_dims=[30, 50, 75, 100, 150], n_neighbors=15, min_dist=0.1):
    """Test different UMAP dimensions and return results"""
    print("\n🔬 Testing different UMAP dimensions...")

    # L2 normalize embeddings first
    embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    umap_results = {}

    for dim in umap_dims:
        print(f"\n📐 Testing {dim} dimensions...")

        # Apply UMAP
        reducer = umap.UMAP(
            n_components=dim,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=42,
            n_jobs=1
        )

        umap_embedding = reducer.fit_transform(embeddings_norm)

        # Standardize UMAP output
        scaler = StandardScaler()
        umap_scaled = scaler.fit_transform(umap_embedding)

        umap_results[dim] = {
            'umap_embedding': umap_embedding,
            'umap_scaled': umap_scaled,
            'reducer': reducer,
            'scaler': scaler
        }

        print(f"   ✅ UMAP {dim}D completed - shape: {umap_scaled.shape}")

    return umap_results

def test_bgmm_clusters(umap_results, n_components_range=[10, 15, 20, 25, 30]):
    """Test BGMM with different numbers of clusters"""
    print("\n🎯 Testing BGMM clustering...")

    clustering_results = {}

    for dim, umap_data in umap_results.items():
        print(f"\n📊 Testing BGMM for {dim}D UMAP...")

        X = umap_data['umap_scaled']
        dim_results = {}

        for n_comp in n_components_range:
            # Fit BGMM with regularization to handle numerical issues
            bgmm = BayesianGaussianMixture(
                n_components=n_comp,
                random_state=42,
                max_iter=200,
                n_init=3,
                reg_covar=1e-6,  # Add regularization
                covariance_type='diag'  # Use diagonal covariance for stability
            )

            try:
                labels = bgmm.fit_predict(X)
            except ValueError as e:
                print(f"   ❌ {n_comp} components failed: {str(e)[:50]}...")
                # Skip this configuration and continue
                continue

            try:
                labels = bgmm.fit_predict(X)
            except ValueError as e:
                print(f"   ❌ {n_comp} components failed: {str(e)[:50]}...")
                # Skip this configuration and continue
                continue

            # Check if we got valid clusters
            n_clusters_found = len(np.unique(labels))
            if n_clusters_found < 2:
                print(f"   ❌ {n_comp} components: Only {n_clusters_found} cluster(s) found, skipping...")
                continue

            # Calculate metrics
            try:
                silhouette = silhouette_score(X, labels)
                log_likelihood = bgmm.score(X)

                # Calculate approximate BIC and AIC manually
                n_samples, n_features = X.shape
                n_params = n_comp * (n_features + 1) if bgmm.covariance_type == 'diag' else n_comp * (n_features + n_features * (n_features + 1) / 2 + 1) - 1
                bic_approx = -2 * log_likelihood * n_samples + n_params * np.log(n_samples)
                aic_approx = -2 * log_likelihood * n_samples + 2 * n_params

                dim_results[n_comp] = {
                    'model': bgmm,
                    'labels': labels,
                    'silhouette': silhouette,
                    'log_likelihood': log_likelihood,
                    'bic': bic_approx,
                    'aic': aic_approx,
                    'n_clusters_found': n_clusters_found
                }

                print(f"   🎯 {n_comp} components: Silhouette={silhouette:.3f}, LogLik={log_likelihood:.2f}, Clusters={n_clusters_found}")

            except Exception as e:
                print(f"   ❌ {n_comp} components: Error calculating metrics - {str(e)[:50]}...")
                continue

        clustering_results[dim] = dim_results

    return clustering_results

def find_best_configuration(clustering_results):
    """Find the best UMAP dimension and cluster number"""
    print("\n🏆 Finding best configuration...")

    best_configs = []

    for dim, dim_results in clustering_results.items():
        for n_comp, results in dim_results.items():
            best_configs.append({
                'umap_dim': dim,
                'n_components': n_comp,
                'silhouette': results['silhouette'],
                'bic': results['bic'],
                'aic': results['aic'],
                'n_clusters_found': results['n_clusters_found']
            })

    # Convert to DataFrame for easy analysis
    config_df = pd.DataFrame(best_configs)

    # Find best by different metrics
    best_silhouette = config_df.loc[config_df['silhouette'].idxmax()]
    best_bic = config_df.loc[config_df['bic'].idxmin()]  # Lower BIC is better
    best_aic = config_df.loc[config_df['aic'].idxmin()]  # Lower AIC is better

    print("\n📈 Best configurations:")
    print(f"🥇 Best Silhouette: {best_silhouette['umap_dim']}D UMAP, {best_silhouette['n_components']} clusters (score: {best_silhouette['silhouette']:.3f})")
    print(f"🥈 Best BIC: {best_bic['umap_dim']}D UMAP, {best_bic['n_components']} clusters (BIC: {best_bic['bic']:.0f})")
    print(f"🥉 Best AIC: {best_aic['umap_dim']}D UMAP, {best_aic['n_components']} clusters (AIC: {best_aic['aic']:.0f})")
    print(f"💡 Note: BIC/AIC values are approximations for BGMM. Silhouette score is most reliable.")

    return config_df, best_silhouette, best_bic, best_aic

def visualize_results(config_df):
    """Create visualizations of the results"""
    print("\n📊 Creating visualizations...")

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Silhouette scores heatmap
    pivot_sil = config_df.pivot(index='n_components', columns='umap_dim', values='silhouette')
    sns.heatmap(pivot_sil, annot=True, fmt='.3f', cmap='viridis', ax=axes[0,0])
    axes[0,0].set_title('Silhouette Scores by UMAP Dim & Clusters')

    # BIC scores heatmap
    pivot_bic = config_df.pivot(index='n_components', columns='umap_dim', values='bic')
    sns.heatmap(pivot_bic, annot=True, fmt='.0f', cmap='viridis_r', ax=axes[0,1])
    axes[0,1].set_title('BIC Scores by UMAP Dim & Clusters (lower=better)')

    # Silhouette by UMAP dimension
    for n_comp in config_df['n_components'].unique():
        subset = config_df[config_df['n_components'] == n_comp]
        axes[1,0].plot(subset['umap_dim'], subset['silhouette'], 'o-', label=f'{n_comp} clusters')
    axes[1,0].set_xlabel('UMAP Dimensions')
    axes[1,0].set_ylabel('Silhouette Score')
    axes[1,0].set_title('Silhouette Score vs UMAP Dimensions')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)

    # BIC by number of clusters
    for dim in config_df['umap_dim'].unique():
        subset = config_df[config_df['umap_dim'] == dim]
        axes[1,1].plot(subset['n_components'], subset['bic'], 'o-', label=f'{dim}D UMAP')
    axes[1,1].set_xlabel('Number of Clusters')
    axes[1,1].set_ylabel('BIC Score')
    axes[1,1].set_title('BIC Score vs Number of Clusters')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def analyze_final_clusters(df, umap_results, clustering_results, best_config):
    """Analyze the final clustering results"""
    print(f"\n🔍 Analyzing final clusters...")
    print(f"Configuration: {best_config['umap_dim']}D UMAP, {best_config['n_components']} clusters")

    # Get the best model results
    dim = int(best_config['umap_dim'])
    n_comp = int(best_config['n_components'])

    labels = clustering_results[dim][n_comp]['labels']

    # Add cluster labels to dataframe
    df_clustered = df.copy()
    df_clustered['cluster'] = labels

    # Analyze clusters
    print(f"\n📊 Cluster distribution:")
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    for cluster_id, count in cluster_counts.items():
        percentage = (count / len(labels)) * 100
        print(f"   Cluster {cluster_id}: {count} questions ({percentage:.1f}%)")

    # Sample questions from each cluster
    print(f"\n📄 Sample questions from each cluster:")
    for cluster_id in sorted(df_clustered['cluster'].unique()):
        cluster_questions = df_clustered[df_clustered['cluster'] == cluster_id]['combined_text']
        sample_question = cluster_questions.iloc[0][:200] + "..." if len(cluster_questions.iloc[0]) > 200 else cluster_questions.iloc[0]
        print(f"\n🏷️  Cluster {cluster_id} (sample):")
        print(f"   {sample_question}")

    return df_clustered

def save_results(df_final, umap_results, clustering_results, config_df, best_config):
    """Save all results to files"""
    print("\n💾 Saving results...")

    import pickle
    import os
    from datetime import datetime

    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"clustering_results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)

    # 1. Save final clustered dataframe
    output_path = f"{results_dir}/questions_clustered.parquet"
    df_final.to_parquet(output_path)
    print(f"   ✅ Clustered questions saved: {output_path}")

    # 2. Save configuration comparison
    config_path = f"{results_dir}/configuration_comparison.csv"
    config_df.to_csv(config_path, index=False)
    print(f"   ✅ Configuration comparison saved: {config_path}")

    # 3. Save best model and UMAP reducer
    dim = int(best_config['umap_dim'])
    n_comp = int(best_config['n_components'])

    best_bgmm = clustering_results[dim][n_comp]['model']
    best_umap_reducer = umap_results[dim]['reducer']
    best_scaler = umap_results[dim]['scaler']

    model_path = f"{results_dir}/best_models.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump({
            'bgmm_model': best_bgmm,
            'umap_reducer': best_umap_reducer,
            'scaler': best_scaler,
            'config': best_config
        }, f)
    print(f"   ✅ Best models saved: {model_path}")

    # 4. Save cluster analysis
    cluster_analysis = []
    for cluster_id in sorted(df_final['cluster'].unique()):
        cluster_data = df_final[df_final['cluster'] == cluster_id]
        cluster_analysis.append({
            'cluster_id': cluster_id,
            'size': len(cluster_data),
            'percentage': (len(cluster_data) / len(df_final)) * 100,
            'avg_text_length': cluster_data['text_length'].mean(),
            'sample_questions': cluster_data['combined_text'].head(3).tolist()
        })

    cluster_df = pd.DataFrame(cluster_analysis)
    cluster_path = f"{results_dir}/cluster_analysis.csv"
    cluster_df.to_csv(cluster_path, index=False)
    print(f"   ✅ Cluster analysis saved: {cluster_path}")

    # 5. Save summary report
    report_path = f"{results_dir}/clustering_report.txt"
    with open(report_path, 'w') as f:
        f.write("🚀 Physics Questions Clustering Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"📊 Dataset: {len(df_final)} questions\n")
        f.write(f"🎯 Best Configuration: {best_config['umap_dim']}D UMAP, {best_config['n_components']} clusters\n")
        f.write(f"📈 Silhouette Score: {best_config['silhouette']:.3f}\n")
        f.write(f"📉 BIC Score: {best_config['bic']:.0f}\n")
        f.write(f"🏷️  Clusters Found: {best_config['n_clusters_found']}\n\n")

        f.write("📊 Cluster Distribution:\n")
        for _, row in cluster_df.iterrows():
            f.write(f"   Cluster {row['cluster_id']}: {row['size']} questions ({row['percentage']:.1f}%)\n")

    print(f"   ✅ Summary report saved: {report_path}")

    # 6. Save visualization
    plt.savefig(f"{results_dir}/clustering_analysis.png", dpi=300, bbox_inches='tight')
    print(f"   ✅ Visualization saved: {results_dir}/clustering_analysis.png")

    print(f"\n📁 All results saved in: {results_dir}/")
    return results_dir

def main():
    """Main pipeline function"""
    print("🚀 Physics Questions Clustering Pipeline")
    print("=" * 50)

    # Load data
    parquet_path = "questions_with_embeddings_indexed.parquet"
    df, embeddings = load_and_prepare_embeddings(parquet_path)

    # Test different UMAP dimensions
    umap_results = test_umap_dimensions(embeddings)

    # Test BGMM clustering
    clustering_results = test_bgmm_clusters(umap_results)

    # Find best configuration
    config_df, best_silhouette, best_bic, best_aic = find_best_configuration(clustering_results)

    # Visualize results
    visualize_results(config_df)

    # Analyze final clusters (using best silhouette score)
    df_final = analyze_final_clusters(df, umap_results, clustering_results, best_silhouette)

    # Save all results
    results_dir = save_results(df_final, umap_results, clustering_results, config_df, best_silhouette)

    print("\n✅ Pipeline completed!")
    print(f"💡 Recommended configuration: {best_silhouette['umap_dim']}D UMAP with {best_silhouette['n_components']} clusters")
    print(f"📁 Results saved in: {results_dir}/")

    return df_final, umap_results, clustering_results, config_df

# Run the pipeline
if __name__ == "__main__":
    df_final, umap_results, clustering_results, config_df = main()