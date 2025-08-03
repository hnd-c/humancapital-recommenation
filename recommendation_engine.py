"""
Complete Recommendation Engine
Integrates enriched vectors + transition matrix to recommend specific questions
"""

import numpy as np
import pandas as pd
from enriched_vector import RichVectorEncoder, load_student_history
from transition_matrix import _build_cooccurrence_transitions, recommend_next_clusters


class QuestionRecommendationEngine:
    def __init__(self):
        """Initialize the complete recommendation system"""
        print("🚀 Initializing Recommendation Engine...")

        # Load question data and clusters
        self.questions_df = pd.read_parquet("final_clustering_results/questions_clustered.parquet")
        self.soft_clusters = np.stack(self.questions_df['soft_cluster'].values)
        print(f"✅ Loaded {len(self.questions_df)} questions with {self.soft_clusters.shape[1]} clusters")

        # Initialize components
        self.encoder = RichVectorEncoder(self.soft_clusters)
        self.transition_matrix = _build_cooccurrence_transitions(alpha=0.1, normalize=True)
        print("✅ Initialized encoder and transition matrix")

    def recommend_questions(self, student_id, objective='balanced', top_k=5):
        """
        Complete recommendation pipeline

        Args:
            student_id: Student identifier
            objective: Learning objective ('coverage', 'efficiency', 'success_rate', 'balanced')
            top_k: Number of questions to recommend

        Returns:
            List of recommended question IDs with scores
        """
        print(f"\n🎯 Generating recommendations for {student_id} with {objective} objective...")

        # 1. Load student history
        student_attempts = load_student_history(student_id)
        if not student_attempts:
            print("⚠️  No student history found, using default recommendations")
            return self._default_recommendations(top_k)

        # 2. Find current question (last attempted)
        current_question = student_attempts[-1]['question_id']
        print(f"📍 Current question: {current_question}")

        # 3. Create enriched state vector
        current_state = self.encoder.encode_student_context(
            current_question=current_question,
            student_attempts=student_attempts,
            objective=objective
        )
        print(f"🧠 Current state vector (top 3 clusters): {np.argsort(current_state)[-3:]}")

        # 4. Apply transition matrix to get next cluster priorities
        next_cluster_priorities = recommend_next_clusters(current_state, self.transition_matrix)
        print(f"➡️  Next priorities (top 3 clusters): {np.argsort(next_cluster_priorities)[-3:]}")

        # 5. Select questions based on cluster priorities
        recommendations = self._select_questions_by_clusters(
            next_cluster_priorities,
            student_attempts,
            top_k
        )

        return recommendations

    def _select_questions_by_clusters(self, cluster_priorities, student_attempts, top_k):
        """Select specific questions based on cluster priorities"""

        # Get attempted question IDs
        attempted_questions = {attempt['question_id'] for attempt in student_attempts}

        # Score all unattempted questions
        question_scores = []

        for q_idx in range(len(self.questions_df)):
            if q_idx not in attempted_questions:
                # Calculate question score based on cluster memberships
                question_clusters = self.soft_clusters[q_idx]

                # Score = weighted sum of cluster priorities
                score = np.sum(question_clusters * cluster_priorities)

                question_scores.append({
                    'question_id': q_idx,
                    'score': score,
                    'primary_cluster': np.argmax(question_clusters),
                    'cluster_strength': np.max(question_clusters)
                })

        # Sort by score and return top_k
        question_scores.sort(key=lambda x: x['score'], reverse=True)
        recommendations = question_scores[:top_k]

        print(f"\n📋 Top {top_k} Recommendations:")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. Question {rec['question_id']}: "
                  f"Score={rec['score']:.3f}, "
                  f"Cluster={rec['primary_cluster']}")

        return recommendations

    def _default_recommendations(self, top_k):
        """Fallback recommendations when no student history"""
        # Recommend random questions from different clusters
        cluster_questions = {}
        for q_idx in range(len(self.questions_df)):
            primary_cluster = np.argmax(self.soft_clusters[q_idx])
            if primary_cluster not in cluster_questions:
                cluster_questions[primary_cluster] = []
            cluster_questions[primary_cluster].append(q_idx)

        # Sample one question from each of the first top_k clusters
        recommendations = []
        for cluster_id in sorted(cluster_questions.keys())[:top_k]:
            if cluster_questions[cluster_id]:
                question_id = np.random.choice(cluster_questions[cluster_id])
                recommendations.append({
                    'question_id': question_id,
                    'score': 1.0,
                    'primary_cluster': cluster_id,
                    'cluster_strength': 1.0
                })

        return recommendations

    def analyze_recommendations(self, student_id, objectives=['coverage', 'efficiency', 'success_rate', 'balanced']):
        """Compare recommendations across different objectives"""
        print(f"\n🔬 Analyzing recommendations for {student_id} across objectives...")

        all_recommendations = {}
        for objective in objectives:
            recs = self.recommend_questions(student_id, objective, top_k=3)
            all_recommendations[objective] = [r['question_id'] for r in recs]
            print(f"\n{objective.upper()}: Questions {all_recommendations[objective]}")

        # Find overlap
        all_questions = set()
        for questions in all_recommendations.values():
            all_questions.update(questions)

        print(f"\n📊 Analysis :")
        print(f"   Total unique questions : {len(all_questions)}")

        # Find questions that appear in multiple objectives
        question_counts = {}
        for questions in all_recommendations.values():
            for q in questions:
                question_counts[q] = question_counts.get(q, 0) + 1

        popular_questions = [q for q, count in question_counts.items() if count > 1]
        if popular_questions:
            print(f"   Questions appearing in multiple objectives: {popular_questions}")

        return all_recommendations


def main():
    """Example usage of the complete recommendation system"""

    # Initialize the engine
    engine = QuestionRecommendationEngine()

    # Test with student
    student_id = "stu_001"

    # Get recommendations for different objectives
    print("="*60)
    recommendations = engine.analyze_recommendations(student_id)

    # Deep dive into one objective
    print("\n" + "="*60)
    print("🔍 Detailed recommendation for BALANCED objective:")
    detailed_recs = engine.recommend_questions(student_id, 'balanced', top_k=10)

    return engine, recommendations


if __name__ == "__main__":
    engine, recommendations = main()