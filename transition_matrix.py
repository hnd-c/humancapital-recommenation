import numpy as np
import pandas as pd

def _normalize_transition_matrix(T):
    """Normalize each row to sum to  1 (valid probability distribution)"""
    T_normalized = T.copy()
    for i in range(T.shape[0]):
        row_sum = T_normalized[i].sum()
        if row_sum > 0:
            T_normalized[i] /= row_sum
        else:
            # If no transitions from cluster i, uniform distribution
            T_normalized[i] = np.ones(T.shape[1]) / T.shape[1]

    return T_normalized


def _build_cooccurrence_transitions(alpha=0.1, normalize=True):
    """
    Build transitions based on how often clusters co-occur in the same questions
    Logic: If a question involves both cluster i and j, there should be transitions i→j and j→i
    """
    df = pd.read_parquet("final_clustering_results/questions_clustered.parquet")
    soft_clusters = np.stack(df['soft_cluster'].values)  # Convert to numpy array
    n_clusters = soft_clusters.shape[1]
    n_questions = soft_clusters.shape[0]
    print(f"✅ Loaded {n_questions} questions with {n_clusters} clusters")
    T = np.zeros((n_clusters, n_clusters))

    # For each question, create transitions between its clusters
    for q in range(n_questions):
        question_memberships = soft_clusters[q]  # 20-dimensional vector

        # Create transitions weighted by membership strength
        for i in range(n_clusters):
            for j in range(n_clusters):
                if i != j:  # No self-transitions initially
                    # Transition strength = geometric mean of memberships
                    transition_strength = np.sqrt(question_memberships[i] * question_memberships[j])
                    T[i, j] += transition_strength

    # Add small self-transition probabilities (students might stay in same concept)
    for i in range(n_clusters):
        T[i, i] = alpha * np.sum(T[i, :])  # Self-transition = alpha * total outgoing

    if normalize:
        T = _normalize_transition_matrix(T)

    return T


def recommend_next_clusters(current_state_vector, transition_matrix):
    """
    Use current student state to recommend next cluster priorities

    Args:
        current_state_vector: 20D probability distribution (from enriched_vector.py)
        transition_matrix: 20x20 transition probabilities

    Returns:
        next_state_vector: 20D probability  distribution for next recommendations
    """
    # Matrix multiplication: current_state @ transition_matrix
    next_state = current_state_vector @ transition_matrix

    # Ensure it's still a valid probability distribution
    next_state = np.maximum(next_state, 0.001)  # Minimum probability
    next_state /= next_state.sum()  # Normalize

    return next_state


def main():
    T = _build_cooccurrence_transitions(alpha=0.1, normalize=True)
    print("📊 Co-occurrence Transition Matrix:")
    print(f"Shape: {T.shape}")
    print(np.round(T, 3))  # Rounded for readability
    print(f"Row sums (should be ~1.0): {T.sum(axis=1)[:5].round(3)}")


if __name__ == "__main__":
    main()
