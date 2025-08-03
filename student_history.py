
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Load question index
questions_df = pd.read_parquet("questions_with_embeddings_indexed.parquet")
questions_df = questions_df.reset_index()[["paper_number", "question_number"]]

# Create question_id from paper_number and question_number
questions_df["question_id"] = questions_df["paper_number"].astype(str) + "_" + questions_df["question_number"].astype(str)

# Device types for realistic distribution
device_types = ["desktop", "mobile", "tablet"]
device_weights = [0.6, 0.3, 0.1]  # Desktop most common, then mobile, then tablet

def generate_realistic_timestamp(days_back_max=30):
    """Generate a random timestamp within the last N days"""
    days_back = random.uniform(0, days_back_max)
    return datetime.now() - timedelta(days=days_back)

def generate_confidence_level():
    """Generate raw confidence level as student would self-report (independent of correctness)"""
    # Students can be overconfident or underconfident regardless of correctness
    return random.choices([1, 2, 3, 4, 5], weights=[0.1, 0.2, 0.4, 0.2, 0.1])[0]

def maybe_generate_history(question_id, prob_attempted=0.3):
    """Generate history for a question with enhanced attributes"""
    if random.random() > prob_attempted:
        return None

    num_attempts = random.randint(1, 3)
    base_timestamp = generate_realistic_timestamp()
    device_type = random.choices(device_types, weights=device_weights)[0]

    history_records = []
    for i in range(num_attempts):
        status = random.choices(
            ["correct", "wrong", "skipped"],
            weights=[0.4, 0.5, 0.1]
        )[0]

        # Generate time spent based on status
        if status == "skipped":
            time_spent = round(random.uniform(5, 30), 2)
        elif status == "correct":
            time_spent = round(random.uniform(20, 180), 2)
        else:  # wrong
            time_spent = round(random.uniform(15, 240), 2)

        # Add some time between attempts (seconds to minutes)
        attempt_timestamp = base_timestamp + timedelta(seconds=random.uniform(0, 3600 * i))

        record = {
            "question_id": question_id,
            "attempt_number": i + 1,
            "status": status,
            "time_spent_sec": time_spent,
            "timestamp": attempt_timestamp,
            "confidence_level": generate_confidence_level(),
            "device_type": device_type  # Same device for all attempts of a question
        }
        history_records.append(record)

    return history_records

# Create student-specific history table
student_id = "stu_001"

# Generate all history records
all_records = []
for _, row in questions_df.iterrows():
    question_id = row["question_id"]
    history = maybe_generate_history(question_id)

    if history:  # If student attempted this question
        for record in history:
            record["student_id"] = student_id
            record["paper_number"] = row["paper_number"]
            record["question_number"] = row["question_number"]
            all_records.append(record)

# Create DataFrame from all records
history_df = pd.DataFrame(all_records)

# Reorder columns to match database schema
column_order = [
    "student_id", "question_id", "paper_number", "question_number",
    "attempt_number", "status", "time_spent_sec", "timestamp",
    "confidence_level", "device_type"
]
history_df = history_df[column_order]

# Sort by timestamp for realistic ordering
history_df = history_df.sort_values("timestamp").reset_index(drop=True)

# Add sequential ID (simulating database SERIAL PRIMARY KEY - unique identifier for each record)
history_df.insert(0, "id", range(1, len(history_df) + 1))

# Save to file
history_df.to_parquet("student_history_stu_001_enhanced.parquet", index=False)

# Show preview and statistics
print("Enhanced Student History Preview:")
print("=" * 50)
print(history_df.head(10))

print(f"\nDataset Statistics:")
print("=" * 50)
print(f"Total records: {len(history_df)}")
print(f"Questions attempted: {history_df['question_id'].nunique()}")
print(f"Total questions available: {len(questions_df)}")
print(f"Attempt rate: {history_df['question_id'].nunique() / len(questions_df):.1%}")

print(f"\nStatus Distribution:")
print(history_df['status'].value_counts(normalize=True).round(3))

print(f"\nDevice Type Distribution:")
print(history_df['device_type'].value_counts(normalize=True).round(3))

print(f"\nConfidence Level Distribution:")
print(history_df['confidence_level'].value_counts().sort_index())

print(f"\nAverage Time Spent by Status:")
print(history_df.groupby('status')['time_spent_sec'].agg(['mean', 'std']).round(2))

# Optional: Create a sample for database insertion
print(f"\nSample record for database insertion:")
print("=" * 50)
sample_record = history_df.iloc[0].to_dict()
for key, value in sample_record.items():
    if key == 'timestamp':
        print(f"{key}: {value.isoformat()}")
    else:
        print(f"{key}: {value}")

# Save a CSV version for easier database import
history_df.to_csv("student_history_stu_001_enhanced.csv", index=False)
print(f"\nFiles saved:")
print("- student_history_stu_001_enhanced.parquet")
print("- student_history_stu_001_enhanced.csv")
