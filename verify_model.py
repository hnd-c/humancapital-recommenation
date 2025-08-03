import pandas as pd

# Load your clustering results
df_clustered = pd.read_parquet("clustering_results_20250731_132853/questions_clustered.parquet")

# Check the index
print(df_clustered.index)
print(df_clustered.head())

# Find all questions from a specific paper
paper_questions = df_clustered.loc['9702_m16_qp_12']
print(f"Paper 9702_m16_qp_12 has {len(paper_questions)} questions")

# Find which cluster question 5 from that paper belongs to
cluster = df_clustered.loc[('9702_m16_qp_12', 5), 'cluster']
print(f"Question 5 from paper 9702_m16_qp_12 is in cluster {cluster}")