import numpy as np
import pandas as pd
from datetime import datetime

class RichVectorEncoder:
    def __init__(self, soft_clusters, question_mapping=None):
        self.soft_clusters = soft_clusters
        self.question_mapping = question_mapping  # Maps question_id strings to integer indices
        self.n_clusters = soft_clusters.shape[1]  # Derive cluster count from data

    def encode_student_context(self, current_question, student_attempts, objective,
                              population_stats=None):
        """
        Create rich vector encoding full student context
        """
        # Convert current_question to index if it's a string
        current_question_idx = self._get_question_index(current_question)
        if current_question_idx is None:
            # Fallback to uniform distribution if question not found
            return np.ones(self.n_clusters) / self.n_clusters

        # Base: Current question's cluster distribution
        base_state = self.soft_clusters[current_question_idx]

        # Student mastery in each cluster
        mastery_encoding = self._encode_mastery(student_attempts)

        # Learning velocity in each cluster
        velocity_encoding = self._encode_learning_velocity(student_attempts)

        # Objective-specific boosts
        objective_encoding = self._encode_objective(objective, student_attempts)

        # Population-informed adjustments (optional)
        if population_stats:
            population_encoding = self._encode_population_context(student_attempts, population_stats)
        else:
            population_encoding = np.zeros(self.n_clusters)

        # Combine using learned weights or heuristics
        enhanced_vector = self._combine_encodings(
            base_state, mastery_encoding, velocity_encoding,
            objective_encoding, population_encoding
        )

        return enhanced_vector

    def _get_question_index(self, question_id):
        """Convert question_id (string or int) to integer index for cluster lookup"""
        if isinstance(question_id, int):
            return question_id if question_id < len(self.soft_clusters) else None
        elif isinstance(question_id, str) and self.question_mapping:
            return self.question_mapping.get(question_id)
        return None

    def _encode_mastery(self, student_attempts):
        """
        Encode mastery per cluster using **all historical attempts**.

        - For each cluster, sum weighted correct attempts.
        - Divide by total weighted attempts (correct + incorrect).
        - Use cluster membership as soft weighting.
        """
        mastery = np.zeros(self.n_clusters)
        attempt_counts = np.zeros(self.n_clusters)

        for attempt in student_attempts:
            question_id = attempt.get('question_id')
            question_idx = self._get_question_index(question_id)

            if question_idx is not None:
                for cluster_idx in range(self.n_clusters):
                    membership = self.soft_clusters[question_idx][cluster_idx]
                    if membership > 0.1:  # Threshold to consider cluster membership
                        attempt_counts[cluster_idx] += membership
                        if attempt['status'] == 'correct':
                            mastery[cluster_idx] += membership

        # Compute mastery as correct / total attempts per cluster
        nonzero_mask = attempt_counts > 0
        mastery[nonzero_mask] = mastery[nonzero_mask] / attempt_counts[nonzero_mask]

        # Clusters with no attempts remain zero mastery
        return mastery

    def _encode_learning_velocity(self, student_attempts):
        """
        Encode learning velocity per cluster using improvement over time.

        Compares early vs recent performance within each cluster.
        Now includes per-cluster data sufficiency checks.
        """
        velocity = np.zeros(self.n_clusters)
        early_correct = np.zeros(self.n_clusters)
        early_total = np.zeros(self.n_clusters)
        recent_correct = np.zeros(self.n_clusters)
        recent_total = np.zeros(self.n_clusters)

        # Sort attempts by timestamp to split into early/recent
        sorted_attempts = sorted(student_attempts, key=lambda x: x.get('timestamp', datetime.min))

        if len(sorted_attempts) < 6:  # Need sufficient data for velocity
            return velocity

        mid_point = len(sorted_attempts) // 2
        early_attempts = sorted_attempts[:mid_point]
        recent_attempts = sorted_attempts[mid_point:]

        # Process early attempts
        for attempt in early_attempts:
            question_id = attempt.get('question_id')
            question_idx = self._get_question_index(question_id)
            if question_idx is not None:
                for cluster_idx in range(self.n_clusters):
                    membership = self.soft_clusters[question_idx][cluster_idx]
                    if membership > 0.1:
                        early_total[cluster_idx] += membership
                        if attempt['status'] == 'correct':
                            early_correct[cluster_idx] += membership

        # Process recent attempts
        for attempt in recent_attempts:
            question_id = attempt.get('question_id')
            question_idx = self._get_question_index(question_id)
            if question_idx is not None:
                for cluster_idx in range(self.n_clusters):
                    membership = self.soft_clusters[question_idx][cluster_idx]
                    if membership > 0.1:
                        recent_total[cluster_idx] += membership
                        if attempt['status'] == 'correct':
                            recent_correct[cluster_idx] += membership

        # Compute improvement: recent_rate - early_rate with per-cluster sufficiency checks
        min_cluster_attempts = 1.0  # Minimum weighted attempts per period per cluster
        for cluster_idx in range(self.n_clusters):
            # Only compute velocity if BOTH periods have sufficient data for this cluster
            if (early_total[cluster_idx] >= min_cluster_attempts and
                recent_total[cluster_idx] >= min_cluster_attempts):

                early_rate = early_correct[cluster_idx] / early_total[cluster_idx]
                recent_rate = recent_correct[cluster_idx] / recent_total[cluster_idx]
                improvement = recent_rate - early_rate
                velocity[cluster_idx] = max(0.0, improvement)  # Only positive improvement
            # else: velocity remains 0 for clusters with insufficient data

        return velocity

    def _encode_objective(self, objective, student_attempts):
        """Encode learning objective as cluster weights"""
        if objective == 'coverage':
            # Boost unexplored clusters
            exposure = self._compute_cluster_exposure(student_attempts)
            max_exposure = np.max(exposure) if np.max(exposure) > 0 else 1
            return (max_exposure - exposure) / max_exposure

        elif objective == 'efficiency':
            # Boost clusters where student learns quickly
            velocity = self._encode_learning_velocity(student_attempts)
            return velocity

        elif objective == 'success_rate':
            # Boost clusters where student likely to succeed
            mastery = self._encode_mastery(student_attempts)
            return mastery

        else:  # balanced
            return np.ones(self.n_clusters) / self.n_clusters

    def _combine_encodings(self, base_state, mastery, velocity, objective, population):
        """
        Intelligently combine different encodings
        """
        # Adaptive weighting based on student profile
        student_confidence = np.mean(mastery)

        if student_confidence > 0.8:  # Advanced student
            # Trust their mastery pattern more
            weights = [0.2, 0.4, 0.2, 0.2, 0.0]
        elif student_confidence < 0.3:  # Struggling student
            # Follow objectives and population patterns more
            weights = [0.4, 0.1, 0.1, 0.3, 0.1]
        else:  # Average student
            weights = [0.3, 0.25, 0.2, 0.2, 0.05]

        combined = (weights[0] * base_state +
                   weights[1] * mastery +
                   weights[2] * velocity +
                   weights[3] * objective +
                   weights[4] * population)

        # Ensure valid probability distribution
        combined = np.maximum(combined, 0.01)  # Minimum probability
        combined /= combined.sum()

        return combined



    def _compute_cluster_exposure(self, student_attempts):
        """Compute how much exposure student has had to each cluster"""
        exposure = np.zeros(self.n_clusters)

        for attempt in student_attempts:
            question_id = attempt.get('question_id')
            question_idx = self._get_question_index(question_id)

            if question_idx is not None:
                # Add cluster memberships weighted by time spent or attempts
                for cluster_idx in range(self.n_clusters):
                    membership = self.soft_clusters[question_idx][cluster_idx]
                    exposure[cluster_idx] += membership

        return exposure

    def _encode_population_context(self, student_attempts, population_stats):
        """Encode how student compares to population in each cluster"""
        population_encoding = np.zeros(self.n_clusters)
        student_correct = np.zeros(self.n_clusters)
        student_total = np.zeros(self.n_clusters)

        # Compute student success rates per cluster efficiently
        for attempt in student_attempts:
            question_id = attempt.get('question_id')
            question_idx = self._get_question_index(question_id)
            if question_idx is not None:
                for cluster_idx in range(self.n_clusters):
                    membership = self.soft_clusters[question_idx][cluster_idx]
                    if membership > 0.1:
                        student_total[cluster_idx] += membership
                        if attempt['status'] == 'correct':
                            student_correct[cluster_idx] += membership

        # Compare to population rates
        for cluster_idx in range(self.n_clusters):
            if student_total[cluster_idx] > 0:
                student_rate = student_correct[cluster_idx] / student_total[cluster_idx]
                population_rate = population_stats.get(f'cluster_{cluster_idx}_avg_success', 0.5)

                # Encode relative performance
                if population_rate > 0:
                    relative_performance = student_rate / population_rate
                    population_encoding[cluster_idx] = min(2.0, relative_performance)  # Cap at 2x

        return population_encoding / 2.0  # Normalize to [0, 1]


def load_student_history(student_id="stu_001"):
    """Load and parse student history from the enhanced flat parquet file"""
    filename = f"student_history_{student_id}_enhanced.parquet"
    try:
        # Load the flat student history
        history_df = pd.read_parquet(filename)
        print(f"📖 Loaded student history: {len(history_df)} total records")

        # Convert to list of dictionaries for easier processing
        student_attempts = []
        for _, row in history_df.iterrows():
            student_attempts.append({
                'id': row['id'],
                'student_id': row['student_id'],
                'question_id': row['question_id'],
                'paper_number': row['paper_number'],
                'question_number': row['question_number'],
                'attempt_number': row['attempt_number'],
                'status': row['status'],
                'time_spent_sec': row['time_spent_sec'],
                'timestamp': row['timestamp'],
                'confidence_level': row['confidence_level'],
                'device_type': row['device_type']
            })

        print(f"✅ Parsed {len(student_attempts)} student attempts")
        print(f"   - Correct: {sum(1 for a in student_attempts if a['status'] == 'correct')}")
        print(f"   - Wrong: {sum(1 for a in student_attempts if a['status'] == 'wrong')}")
        print(f"   - Skipped: {sum(1 for a in student_attempts if a['status'] == 'skipped')}")

        return student_attempts

    except FileNotFoundError:
        print(f"❌ File {filename} not found")
        return []
    except Exception as e:
        print(f"❌ Error loading student history: {e}")
        return []


def create_question_mapping():
    """Create mapping from question_id strings to integer indices"""
    try:
        # Load the original questions with embeddings
        questions_df = pd.read_parquet("questions_with_embeddings_indexed.parquet")
        questions_df = questions_df.reset_index()

        # Create question_id from paper_number and question_number
        questions_df["question_id"] = (questions_df["paper_number"].astype(str) + "_" +
                                      questions_df["question_number"].astype(str))

        # Create mapping from question_id string to integer index
        question_mapping = {}
        for idx, row in questions_df.iterrows():
            question_mapping[row["question_id"]] = idx

        print(f"📋 Created mapping for {len(question_mapping)} questions")
        return question_mapping

    except Exception as e:
        print(f"❌ Error creating question mapping: {e}")
        return {}


def create_enriched_vector_example():
    """Example of how to use the RichVectorEncoder with flat student history"""

    # 1. Load the soft clusters
    print("📊 Loading question clusters...")
    df_questions = pd.read_parquet("final_clustering_results/questions_clustered.parquet")
    soft_clusters = np.stack(df_questions['soft_cluster'].values)
    print(f"✅ Loaded {len(soft_clusters)} questions with {soft_clusters.shape[1]} clusters")

    # 2. Create question mapping
    print("\n🗂️ Creating question mapping...")
    question_mapping = create_question_mapping()

    # 3. Initialize the encoder
    encoder = RichVectorEncoder(soft_clusters, question_mapping)

    # 4. Load student history
    print("\n👤 Loading student history...")
    student_attempts = load_student_history("stu_001")

    if not student_attempts:
        print("⚠️  No student history found")
        return None, []

    # 5. Create enriched vectors for different scenarios
    print("\n🧮 Creating enriched vectors...")

    # Use a real question from the student's history
    sample_question = student_attempts[0]['question_id']
    print(f"📝 Using sample question: {sample_question}")

    # Different learning objectives
    objectives = ['coverage', 'efficiency', 'success_rate', 'balanced']

    for objective in objectives:
        try:
            enriched_vector = encoder.encode_student_context(
                current_question=sample_question,
                student_attempts=student_attempts,
                objective=objective
            )

            print(f"\n📈 {objective.upper()} objective:")
            print(f"   Top 5 clusters: {np.argsort(enriched_vector)[-5:]}")
            print(f"   Probabilities: {np.sort(enriched_vector)[-5:].round(3)}")

        except Exception as e:
            print(f"❌ Error with {objective}: {e}")

    return encoder, student_attempts


def analyze_student_performance():
    """Analyze student performance across clusters using the flat structure"""
    print("🧪 Analyzing student performance...")

    # Load student attempts
    student_attempts = load_student_history("stu_001")
    if not student_attempts:
        return

    # Load clusters and mapping
    df_questions = pd.read_parquet("final_clustering_results/questions_clustered.parquet")
    soft_clusters = np.stack(df_questions['soft_cluster'].values)
    question_mapping = create_question_mapping()

    print("\n📊 Performance Analysis:")
    cluster_stats = {}

    for attempt in student_attempts:
        question_id = attempt['question_id']
        question_idx = question_mapping.get(question_id)

        if question_idx is not None and question_idx < len(soft_clusters):
            # Find primary cluster (highest membership)
            primary_cluster = np.argmax(soft_clusters[question_idx])

            if primary_cluster not in cluster_stats:
                cluster_stats[primary_cluster] = {
                    'total': 0, 'correct': 0, 'total_time': 0,
                    'confidence_sum': 0, 'devices': set()
                }

            stats = cluster_stats[primary_cluster]
            stats['total'] += 1
            stats['total_time'] += attempt['time_spent_sec']
            stats['confidence_sum'] += attempt['confidence_level']
            stats['devices'].add(attempt['device_type'])

            if attempt['status'] == 'correct':
                stats['correct'] += 1

    # Show cluster performance
    print("\nTop 10 clusters by activity:")
    sorted_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['total'], reverse=True)[:10]

    for cluster_id, stats in sorted_clusters:
        if stats['total'] > 0:
            success_rate = stats['correct'] / stats['total']
            avg_time = stats['total_time'] / stats['total']
            avg_confidence = stats['confidence_sum'] / stats['total']

            print(f"   Cluster {cluster_id}: {success_rate:.1%} success, "
                  f"{avg_time:.0f}s avg, {avg_confidence:.1f} confidence "
                  f"({stats['total']} attempts)")

    return cluster_stats


if __name__ == "__main__":
    # Run the improved analysis
    print("🚀 Running improved enriched vector analysis...")
    encoder, student_attempts = create_enriched_vector_example()

    if encoder and student_attempts:
        print("\n" + "="*60)
        analyze_student_performance()
    else:
        print("❌ Cannot proceed without valid student history")