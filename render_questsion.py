import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import warnings
import random
import os
from datetime import datetime
warnings.filterwarnings('ignore')

class QuestionRenderer:
    def __init__(self, parquet_path="final_clustering_results/questions_clustered.parquet", output_dir="question_visual"):
        """
        Initialize the Question Renderer with the parquet file
        """
        self.parquet_path = parquet_path
        self.output_dir = output_dir
        self.df = None
        self.create_output_directory()
        self.load_data()

    def create_output_directory(self):
        """Create output directory if it doesn't exist"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"📁 Created output directory: {self.output_dir}")
        else:
            print(f"📁 Using existing output directory: {self.output_dir}")

    def load_data(self):
        """Load the parquet file containing question data"""
        try:
            print(f"📖 Loading data from: {self.parquet_path}")
            self.df = pd.read_parquet(self.parquet_path)
            print(f"✅ Successfully loaded {len(self.df):,} questions")

            # Check if required columns exist
            required_cols = ['images', 'combined_text']
            missing_cols = [col for col in required_cols if col not in self.df.columns]
            if missing_cols:
                print(f"⚠️  Missing columns: {missing_cols}")

            # Extract paper and question info if not already present
            if 'paper_number' not in self.df.columns or 'question_number' not in self.df.columns:
                self.extract_paper_question_info()

        except Exception as e:
            print(f"❌ Error loading data: {e}")
            self.df = None

    def extract_paper_question_info(self):
        """Extract paper and question numbers from existing columns, index, or image paths"""

        # Check if paper_number and question_number columns already exist
        has_paper_col = 'paper_number' in self.df.columns
        has_question_col = 'question_number' in self.df.columns

        if has_paper_col and has_question_col:
            print("✅ Using existing paper_number and question_number columns")
            return

        # Try to extract from index if it's a MultiIndex
        if isinstance(self.df.index, pd.MultiIndex):
            print("🔍 Extracting paper and question info from MultiIndex...")
            if len(self.df.index.names) >= 2:
                if not has_paper_col:
                    self.df['paper_number'] = self.df.index.get_level_values(0)
                if not has_question_col:
                    self.df['question_number'] = self.df.index.get_level_values(1)
                return

        # Try to extract from regular index if it contains paper_question format
        if not has_paper_col or not has_question_col:
            print("🔍 Attempting to extract from index...")
            try:
                # Check if index contains identifiers like "paper_question" format
                sample_idx = str(self.df.index[0])
                if '_' in sample_idx:
                    def extract_from_index_id(idx_val):
                        parts = str(idx_val).split('_')
                        if len(parts) >= 2:
                            return parts[0], parts[1]
                        return None, None

                    extracted_info = [extract_from_index_id(idx) for idx in self.df.index]
                    if not has_paper_col:
                        self.df['paper_number'] = [info[0] for info in extracted_info]
                    if not has_question_col:
                        self.df['question_number'] = [info[1] for info in extracted_info]
                    print("✅ Extracted from index format")
                    return
            except Exception:
                pass

        # Fallback: extract from image paths
        print("🔍 Extracting paper and question information from image paths...")

        def extract_info_from_path(images_list):
            if not images_list or len(images_list) == 0:
                return None, None

            # Take the first image path to extract info
            first_image = images_list[0]
            try:
                # Extract from path like: p1_images/9702_m16_qp_12/...
                parts = Path(first_image).parts
                if len(parts) >= 2:
                    folder_name = parts[1]  # e.g., "9702_m16_qp_12"
                    paper_parts = folder_name.split('_')
                    if len(paper_parts) >= 3:
                        paper_number = paper_parts[0]  # "9702"
                        qp_part = paper_parts[-1]  # "12"
                        return paper_number, qp_part
            except Exception:
                pass
            return None, None

        # Apply extraction to all rows
        if 'images' in self.df.columns:
            extracted_info = self.df['images'].apply(extract_info_from_path)

            if not has_paper_col:
                self.df['paper_number'] = [info[0] for info in extracted_info]
            if not has_question_col:
                self.df['question_number'] = [info[1] for info in extracted_info]
            print("✅ Extracted from image paths")
        else:
            print("⚠️  Could not extract paper/question numbers - no suitable data found")

    def render_question(self, index=0, figsize=(12, 16), save_output=True):
        """
        Render a specific question by index
        """
        if self.df is None:
            print("❌ No data loaded")
            return

        if index >= len(self.df) or index < 0:
            print(f"❌ Invalid index. Choose between 0 and {len(self.df)-1}")
            return

        row = self.df.iloc[index]

        # Display header information
        self.display_question_header(row, index)

        # Display images with vertical layout and saving
        self.display_question_with_images(row, index, figsize, save_output=save_output)

        # Display text content
        self.display_question_text(row)

    def display_question_header(self, row, index):
        """Display question header information"""
        print("=" * 80)
        print(f"📋 QUESTION {index + 1}")
        print("=" * 80)

        # Paper and question info
        paper_num = row.get('paper_number', 'Unknown')
        question_num = row.get('question_number', 'Unknown')
        print(f"📄 Paper Number: {paper_num}")
        print(f"🔢 Question Number: {question_num}")

        # Additional metadata
        if 'cluster' in row:
            print(f"🏷️  Cluster: {row['cluster']}")
        if 'text_length' in row:
            print(f"📏 Text Length: {row['text_length']} characters")
        if 'num_images' in row:
            print(f"🖼️  Number of Images: {row['num_images']}")

        print("-" * 80)

    def display_question_images(self, row, fig):
        """Display all images for the question"""
        images = row['images']

        # Handle both list and array types
        if images is None or (hasattr(images, '__len__') and len(images) == 0):
            print("📷 No images available for this question")
            return

        # Calculate grid layout for images
        num_images = len(images)
        if num_images == 1:
            cols = 1
        elif num_images == 2:
            cols = 2
        elif num_images <= 4:
            cols = 2
        elif num_images <= 6:
            cols = 3
        else:
            cols = 3

        print(f"🖼️  Displaying {num_images} images:")

        # Display each image
        for i, img_path in enumerate(images[:9]):  # Limit to 9 images max
            if not Path(img_path).exists():
                print(f"   ⚠️  Image not found: {img_path}")
                continue

            try:
                # Create subplot for each image
                ax = fig.add_subplot(2, max(cols, 2), i + 1 + max(cols, 2))

                # Load and display image
                img = mpimg.imread(img_path)
                ax.imshow(img)
                ax.set_title(f"Image {i+1}", fontsize=10)
                ax.axis('off')

                # Print image info
                img_name = Path(img_path).name
                print(f"   {i+1}. {img_name}")

            except Exception as e:
                print(f"   ❌ Error loading image {i+1}: {e}")

    def display_question_text(self, row):
        """Display question text content"""
        combined_text = row.get('combined_text', 'No text available')

        print("\n📝 Question Text:")
        print("-" * 80)

        # Format text nicely
        text_lines = combined_text.split('\n')
        for line in text_lines:
            if line.strip():
                print(f"   {line.strip()}")

        print("-" * 80)

    def browse_questions(self, start_index=0, num_questions=5):
        """
        Browse through multiple questions
        """
        if self.df is None:
            print("❌ No data loaded")
            return

        end_index = min(start_index + num_questions, len(self.df))

        print(f"\n🔍 Browsing questions {start_index + 1} to {end_index}")
        print("=" * 100)

        for i in range(start_index, end_index):
            self.render_question_summary(i)
            print()

    def render_question_summary(self, index):
        """Render a summary view of a question without images"""
        if self.df is None or index >= len(self.df):
            return

        row = self.df.iloc[index]

        paper_num = row.get('paper_number', 'Unknown')
        question_num = row.get('question_number', 'Unknown')
        num_images = len(row.get('images', []))
        text_preview = str(row.get('combined_text', ''))[:150]

        print(f"📋 Question {index + 1} | Paper: {paper_num} | Q#: {question_num} | Images: {num_images}")
        print(f"   Preview: {text_preview}{'...' if len(text_preview) >= 150 else ''}")

    def search_by_paper(self, paper_number):
        """Search questions by paper number"""
        if self.df is None:
            print("❌ No data loaded")
            return

        if 'paper_number' not in self.df.columns:
            print("❌ Paper number information not available")
            return

        filtered_df = self.df[self.df['paper_number'] == str(paper_number)]

        if len(filtered_df) == 0:
            print(f"❌ No questions found for paper {paper_number}")
            return

        print(f"📄 Found {len(filtered_df)} questions for paper {paper_number}")
        print("-" * 60)

        for i, (original_idx, row) in enumerate(filtered_df.iterrows()):
            question_num = row.get('question_number', 'Unknown')
            text_preview = str(row.get('combined_text', ''))[:100]
            print(f"   {i+1}. Q{question_num} (Index: {original_idx})")
            print(f"      {text_preview}{'...' if len(text_preview) >= 100 else ''}")

    def get_papers_list(self):
        """Get list of available papers"""
        if self.df is None or 'paper_number' not in self.df.columns:
            print("❌ Paper information not available")
            return []

        papers = self.df['paper_number'].value_counts().sort_index()
        print("📄 Available Papers:")
        for paper, count in papers.items():
            print(f"   Paper {paper}: {count} questions")

        return papers.index.tolist()

    def render_random_questions(self, num_questions=10, show_images=True, save_output=True, figsize=(12, 16)):
        """
        Render random questions from the dataset

        Args:
            num_questions: Number of random questions to show
            show_images: If True, display actual images. If False, just list image names
            save_output: If True, save visualizations to output directory
            figsize: Figure size for image display
        """
        if self.df is None:
            print("❌ No data loaded")
            return

        if num_questions > len(self.df):
            num_questions = len(self.df)
            print(f"⚠️  Requested {num_questions} questions, but only {len(self.df)} available")

        # Get random indices
        random_indices = random.sample(range(len(self.df)), num_questions)

        display_type = "with images" if show_images else "text only"
        save_text = " + saving" if save_output and show_images else ""
        print(f"🎲 Rendering {num_questions} random questions ({display_type}{save_text}):")
        print("=" * 100)

        for i, idx in enumerate(random_indices):
            print(f"\n{'='*20} RANDOM QUESTION {i+1}/{num_questions} {'='*20}")
            print(f"📍 Dataset Index: {idx}")

            row = self.df.iloc[idx]

            # Display header information
            self.display_question_header_compact(row, idx)

            # Display images - actual images or just list
            if show_images:
                self.display_question_with_images(row, idx, figsize, save_output=save_output)
            else:
                self.display_question_images_compact(row)

            # Display text content
            self.display_question_text_compact(row)

            print("-" * 100)

        print(f"\n✅ Completed rendering {num_questions} random questions!")
        if save_output and show_images:
            print(f"📁 Saved visualizations to: {self.output_dir}")

    def render_random_questions_text_only(self, num_questions=10):
        """Quick method to render random questions without displaying images"""
        return self.render_random_questions(num_questions, show_images=False)

    def display_question_header_compact(self, row, index):
        """Display compact question header information"""
        paper_num = row.get('paper_number', 'Unknown')
        question_num = row.get('question_number', 'Unknown')

        info_parts = []
        info_parts.append(f"📄 Paper: {paper_num}")
        info_parts.append(f"🔢 Question: {question_num}")

        if 'cluster' in row:
            info_parts.append(f"🏷️ Cluster: {row['cluster']}")
        if 'num_images' in row:
            info_parts.append(f"🖼️ Images: {row['num_images']}")
        if 'text_length' in row:
            info_parts.append(f"📏 Length: {row['text_length']} chars")

        print(" | ".join(info_parts))

    def display_question_images_compact(self, row):
        """Display question images in compact format"""
        images = row.get('images', [])

        # Handle both list and array types
        if images is None or (hasattr(images, '__len__') and len(images) == 0):
            print("📷 No images available")
            return

        print(f"🖼️  Images ({len(images)}):")
        for i, img_path in enumerate(images):
            img_name = Path(img_path).name
            exists = "✅" if Path(img_path).exists() else "❌"
            print(f"   {i+1}. {exists} {img_name}")

    def display_question_text_compact(self, row):
        """Display question text in compact format"""
        combined_text = row.get('combined_text', 'No text available')

        # Show first 300 characters
        text_preview = combined_text[:300]
        if len(combined_text) > 300:
            text_preview += "..."

        print("📝 Text Preview:")
        print(f"   {text_preview}")

    def display_question_with_images(self, row, index, figsize=(12, 16), save_output=True):
        """Display question with actual rendered images arranged vertically"""
        images = row.get('images', [])

        if images is None or (hasattr(images, '__len__') and len(images) == 0):
            print("📷 No images to display")
            return

        # Create figure for images
        num_images = len(images)
        if num_images == 0:
            return

        # Arrange images vertically (top to bottom)
        # Calculate figure height based on number of images
        image_height = 4  # Height per image
        total_height = max(image_height * num_images, 8)
        figsize = (figsize[0], total_height)

        # Create vertical layout (num_images rows, 1 column)
        fig, axes = plt.subplots(num_images, 1, figsize=figsize)
        if num_images == 1:
            axes = [axes]

        # Display images vertically in order
        images_displayed = 0
        for i, img_path in enumerate(images):
            ax = axes[i]

            if not Path(img_path).exists():
                ax.text(0.5, 0.5, f'Image {i+1}\nNot Found\n{Path(img_path).name}',
                       ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
            else:
                try:
                    # Load and display image
                    img = mpimg.imread(img_path)
                    ax.imshow(img)

                    # Add image info as title
                    img_name = Path(img_path).name
                    ax.set_title(f'Image {i+1}: {img_name}', fontsize=10, pad=10)
                    images_displayed += 1
                except Exception as e:
                    ax.text(0.5, 0.5, f'Error loading Image {i+1}\n{str(e)[:100]}...',
                           ha='center', va='center', transform=ax.transAxes, fontsize=10)
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1)

            ax.axis('off')

        # Set main title with question info
        paper_num = row.get('paper_number', 'Unknown')
        question_num = row.get('question_number', 'Unknown')
        cluster = row.get('cluster', 'Unknown')
        text_length = row.get('text_length', 'Unknown')

        title_text = f'Paper {paper_num} - Question {question_num} (Index: {index})\n'
        title_text += f'Cluster: {cluster} | Images: {num_images} | Text Length: {text_length} chars'

        plt.suptitle(title_text, fontsize=14, fontweight='bold', y=0.98)

        plt.tight_layout(rect=[0, 0, 1, 0.96])  # Leave space for title

        # Save the figure if requested
        if save_output:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"question_{paper_num}_q{question_num}_idx{index}_{timestamp}.png"
            save_path = os.path.join(self.output_dir, filename)

            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"💾 Saved: {save_path}")

        print(f"🖼️  Displaying {images_displayed}/{num_images} images vertically:")
        plt.close(fig)  # silently closes the figure after saving



# Convenience functions
def load_renderer():
    """Load and return a QuestionRenderer instance"""
    return QuestionRenderer()

def render_question(index=0, save_output=True):
    """Quick function to render a specific question"""
    renderer = load_renderer()
    renderer.render_question(index, save_output=save_output)

def browse_questions(start=0, count=5):
    """Quick function to browse questions"""
    renderer = load_renderer()
    renderer.browse_questions(start, count)

def search_paper(paper_number):
    """Quick function to search by paper number"""
    renderer = load_renderer()
    renderer.search_by_paper(paper_number)

def render_random_questions(count=10, show_images=True, save_output=True):
    """Quick function to render random questions"""
    renderer = load_renderer()
    renderer.render_random_questions(count, show_images, save_output)

def render_random_questions_text_only(count=10):
    """Quick function to render random questions without images"""
    renderer = load_renderer()
    renderer.render_random_questions_text_only(count)


# Main execution
if __name__ == "__main__":
    print("🎨 Question Renderer")
    print("=" * 50)

    # Create renderer instance
    renderer = QuestionRenderer()

    if renderer.df is not None:
        print("\n🎯 Available Commands:")
        print("   renderer.render_question(index)               - Render specific question (vertical images + save)")
        print("   renderer.render_random_questions(n)           - Render n random questions (vertical images + save)")
        print("   renderer.render_random_questions_text_only(n) - Render n random questions (text only)")
        print("   renderer.browse_questions(start, n)           - Browse multiple questions (text only)")
        print("   renderer.search_by_paper(number)              - Search by paper number")
        print("   renderer.get_papers_list()                    - List all papers")

        print("\n📊 Quick Stats:")
        print(f"   Total questions: {len(renderer.df):,}")
        if 'paper_number' in renderer.df.columns:
            unique_papers = renderer.df['paper_number'].nunique()
            print(f"   Unique papers: {unique_papers}")

        print("\n💡 Example usage:")
        print("   renderer.render_question(0)                   # Show specific question (vertical + save)")
        print("   renderer.render_random_questions(3)           # Show 3 random questions (vertical + save)")
        print("   renderer.render_random_questions_text_only(10) # Show 10 random questions (no images)")
        print("   renderer.browse_questions(0, 5)               # Browse first 5 questions (text only)")

        # Show 2 random questions by default (with actual images displayed and saved)
        print("\n🎲 Rendering 2 random questions with vertical images (saved to question_visual/):")
        print("-" * 50)
        renderer.render_random_questions(10, show_images=True, save_output=True)
