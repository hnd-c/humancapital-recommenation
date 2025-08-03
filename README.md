# Human Capital Recommendation Engine

A sophisticated adaptive learning recommendation system that uses:

- **Enriched Vector Encoding**: Creates rich 20D vectors encoding student context, mastery, and learning objectives
- **Transition Matrix**: Models topic flow patterns based on question co-occurrence  
- **Similarity Search**: Converts cluster priorities to specific question recommendations

## Core Components

1. `enriched_vector.py` - Student context encoding with multiple learning objectives
2. `transition_matrix.py` - Topic transition modeling based on co-occurrence patterns
3. `recommendation_engine.py` - Complete pipeline integrating all components
4. `student_history.py` - Student performance history generation

## Usage

```python
from recommendation_engine import QuestionRecommendationEngine

# Initialize the engine
engine = QuestionRecommendationEngine()

# Get personalized recommendations
recommendations = engine.recommend_questions(
    student_id="stu_001", 
    objective="balanced",
    top_k=5
)
```

## Learning Objectives

- `coverage`: Explore unexplored topics
- `efficiency`: Focus on areas of rapid learning
- `success_rate`: Build confidence with likely successes
- `balanced`: Mixed approach balancing all factors
