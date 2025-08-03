import pandas as pd
import numpy as np
from pathlib import Path

path = "final_clustering_results/questions_clustered.parquet"
#path = "student_history_stu_001.parquet"

def inspect_parquet_file(file_path=path):
    """
    Inspect the questions with embeddings parquet file
    """
    print("🔍 Parquet File Inspector")
    print("=" * 50)

    # Check if file exists
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        return

    try:
        # Load the parquet file
        print(f"📖 Loading: {file_path}")
        df = pd.read_parquet(file_path)

        # Basic information
        print(f"\n📊 Basic Information:")
        print(f"   Rows: {len(df):,}")
        print(f"   Columns: {len(df.columns):,}")
        print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

        # Column information
        print(f"\n📋 Columns:")
        for i, col in enumerate(df.columns):
            dtype = df[col].dtype
            non_null = df[col].count()
            null_count = len(df) - non_null
            print(f"   {i+1:2d}. {col:<25} ({dtype}) - {non_null:,} non-null, {null_count:,} null")

        # Check for embeddings
        if 'has_embedding' in df.columns:
            embedding_count = df['has_embedding'].sum() if df['has_embedding'].dtype == bool else (df['has_embedding'] == True).sum()
            print(f"\n🧠 Embeddings:")
            print(f"   Questions with embeddings: {embedding_count:,}")
            print(f"   Questions without embeddings: {len(df) - embedding_count:,}")
            print(f"   Embedding coverage: {embedding_count/len(df)*100:.1f}%")

            # Check embedding dimensions if embeddings exist
            if embedding_count > 0 and 'embedding' in df.columns:
                embeddings_df = df[df['has_embedding'] == True]
                if len(embeddings_df) > 0:
                    sample_embedding = embeddings_df['embedding'].iloc[0]
                    if isinstance(sample_embedding, (list, np.ndarray)):
                        print(f"   Embedding dimension: {len(sample_embedding)}")
                    else:
                        print(f"   Embedding type: {type(sample_embedding)}")

        # Question information
        if 'question_number' in df.columns:
            print(f"\n📝 Question Information:")
            print(f"   Question numbers range: {df['question_number'].min()} to {df['question_number'].max()}")
            print(f"   Unique question numbers: {df['question_number'].nunique():,}")

        if 'paper_number' in df.columns:
            print(f"   Unique papers: {df['paper_number'].nunique():,}")
            paper_counts = df['paper_number'].value_counts().head(10)
            print(f"   Top papers by question count:")
            for paper, count in paper_counts.items():
                print(f"     {paper}: {count} questions")

        # Text information
        text_columns = [col for col in df.columns if 'text' in col.lower()]
        if text_columns:
            print(f"\n📄 Text Columns:")
            for col in text_columns:
                if df[col].dtype == 'object':
                    non_empty = df[col].notna().sum()
                    avg_length = df[col].dropna().astype(str).str.len().mean()
                    print(f"   {col}: {non_empty:,} non-empty, avg length: {avg_length:.0f} chars")

        # Sample data
        print(f"\n🔬 Sample Data (first 3 rows):")
        display_columns = [col for col in df.columns if col != 'embedding'][:6]  # Exclude embedding for readability
        sample_df = df[display_columns].head(3)

        for i, (_, row) in enumerate(sample_df.iterrows()):
            print(f"\n   Row {i+1}:")
            for col in display_columns:
                value = row[col]
                if isinstance(value, str) and len(value) > 100:
                    value = value[:100] + "..."
                print(f"     {col}: {value}")

        # Data types summary
        print(f"\n🏷️  Data Types Summary:")
        dtype_counts = df.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            print(f"   {dtype}: {count} columns")

        # Missing data summary
        print(f"\n❓ Missing Data Summary:")
        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
        if len(missing_data) > 0:
            for col, missing_count in missing_data.items():
                percentage = missing_count / len(df) * 100
                print(f"   {col}: {missing_count:,} ({percentage:.1f}%)")
        else:
            print("   ✅ No missing data found!")

        print(f"\n✅ Inspection complete!")

        return df

    except Exception as e:
        print(f"❌ Error reading parquet file: {str(e)}")
        return None

def main():
    """Main function"""
    df = inspect_parquet_file()

    if df is not None:
        print(f"\n💡 Data loaded successfully! Available as 'df' variable")
        print(f"💡 Use df.head(), df.info(), df.describe() for more exploration")

        # Ask if user wants to see more details
        print(f"\n🔍 Want to explore specific aspects?")
        print(f"   - Embedding analysis: inspect_embeddings(df)")
        print(f"   - Text analysis: inspect_text_data(df)")
        print(f"   - Paper analysis: inspect_papers(df)")

def inspect_embeddings(df):
    """Detailed embedding inspection"""
    if 'embedding' not in df.columns:
        print("❌ No embedding column found")
        return

    print("\n🧠 Detailed Embedding Analysis:")
    embeddings_df = df[df['has_embedding'] == True]

    if len(embeddings_df) > 0:
        embeddings = np.vstack(embeddings_df['embedding'].tolist())
        print(f"   Embedding matrix shape: {embeddings.shape}")
        print(f"   Embedding statistics:")
        print(f"     Mean: {embeddings.mean():.4f}")
        print(f"     Std: {embeddings.std():.4f}")
        print(f"     Min: {embeddings.min():.4f}")
        print(f"     Max: {embeddings.max():.4f}")

def inspect_text_data(df):
    """Detailed text data inspection"""
    text_columns = [col for col in df.columns if 'text' in col.lower()]

    print(f"\n📄 Detailed Text Analysis:")
    for col in text_columns:
        if col in df.columns and df[col].dtype == 'object':
            texts = df[col].dropna().astype(str)
            print(f"\n   {col}:")
            print(f"     Total entries: {len(texts)}")
            print(f"     Average length: {texts.str.len().mean():.0f} characters")
            print(f"     Min length: {texts.str.len().min()}")
            print(f"     Max length: {texts.str.len().max()}")
            print(f"     Example: '{texts.iloc[0][:200]}...'")

def inspect_papers(df):
    """Detailed paper analysis"""
    if 'paper_number' not in df.columns:
        print("❌ No paper_number column found")
        return

    print(f"\n📋 Detailed Paper Analysis:")
    paper_stats = df.groupby('paper_number').agg({
        'question_number': ['count', 'min', 'max'],
        'has_embedding': 'sum' if 'has_embedding' in df.columns else 'count'
    }).round(2)

    print(f"   Papers with most questions:")
    print(paper_stats.head(10))

if __name__ == "__main__":
    main()
