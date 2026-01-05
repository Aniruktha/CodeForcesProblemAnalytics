# Codeforces Problem Recommender - Data Preprocessing
# Milestone 1: Data Preprocessing

import pandas as pd
import ast
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Any
import re
from collections import Counter

# Set display options for better notebook output
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 100)

# Step 1: Load and examine the raw dataset
print("=" * 60)
print("STEP 1: LOADING AND EXAMINING RAW DATASET")
print("=" * 60)

# Load the dataset
df_raw = pd.read_csv("raw_dataset.csv")

print(f"Dataset shape: {df_raw.shape}")
print(f"Columns: {df_raw.columns.tolist()}")
print("\nFirst 5 rows:")
print(df_raw.head())

print("\nData types:")
print(df_raw.dtypes)

print("\nNull values count:")
null_counts = df_raw.isnull().sum()
print(null_counts[null_counts > 0])

print("\nBasic statistics:")
print(df_raw.describe())

# Step 2: Analyze the problem_tags column structure
print("\n" + "=" * 60)
print("STEP 2: ANALYZING PROBLEM_TAGS COLUMN STRUCTURE")
print("=" * 60)

if 'problem_tags' in df_raw.columns:
    print("Sample problem_tags values:")
    sample_tags = df_raw['problem_tags'].dropna().head(10)
    for i, tag in enumerate(sample_tags):
        print(f"{i+1}. {repr(tag)}")
    
    print(f"\nUnique problem_tags data types: {df_raw['problem_tags'].apply(type).value_counts()}")

# Also check problem_difficulty column
if 'problem_dificulty' in df_raw.columns:
    print("\nSample problem_dificulty values:")
    sample_difficulty = df_raw['problem_dificulty'].dropna().head(10)
    for i, diff in enumerate(sample_difficulty):
        print(f"{i+1}. {repr(diff)}")
    
    print(f"\nUnique problem_dificulty data types: {df_raw['problem_dificulty'].apply(type).value_counts()}")

# Step 3: Define cleaning functions
print("\n" + "=" * 60)
print("STEP 3: DEFINING CLEANING FUNCTIONS")
print("=" * 60)

def clean_tags_column(tags_str: str) -> List[str]:
    """
    Parse tags column from string representation to list.
    Handles various formats like "['tag1', 'tag2']" or "tag1,tag2"
    """
    if pd.isna(tags_str) or tags_str == '':
        return []
    
    try:
        # First try ast.literal_eval for proper list strings
        if tags_str.startswith('[') and tags_str.endswith(']'):
            return ast.literal_eval(tags_str)
        
        # Handle comma-separated strings
        if ',' in tags_str:
            return [tag.strip().strip("'\"") for tag in tags_str.split(',')]
        
        # Handle space-separated strings
        if ' ' in tags_str:
            return [tag.strip().strip("'\"") for tag in tags_str.split()]
        
        # Single tag
        return [tags_str.strip().strip("'\"")]
    
    except (ValueError, SyntaxError):
        # Fallback: try to extract tags using regex
        tags = re.findall(r"'([^'])'|\"([^\"])\"", tags_str)
        return [tag[0] or tag[1] for tag in tags if tag[0] or tag[1]]

def clean_rating_column(rating_value: Any) -> int:
    """
    Clean and convert rating column to integer.
    """
    if pd.isna(rating_value):
        return None
    
    try:
        # Handle string representations
        if isinstance(rating_value, str):
            rating_value = rating_value.strip()
            if rating_value == '' or rating_value.lower() == 'nan':
                return None
            rating_value = float(rating_value)
        
        # Convert to int
        return int(rating_value)
    
    except (ValueError, TypeError):
        return None

print("✅ Cleaning functions defined")

# Step 4: Apply cleaning transformations
print("\n" + "=" * 60)
print("STEP 4: APPLYING CLEANING TRANSFORMATIONS")
print("=" * 60)

# Create a copy for processing
df_cleaned = df_raw.copy()

# Clean problem_tags column
if 'problem_tags' in df_cleaned.columns:
    print("Cleaning problem_tags column...")
    df_cleaned['problem_tags'] = df_cleaned['problem_tags'].apply(clean_tags_column)
    print("Sample cleaned problem_tags:")
    for i, tags in enumerate(df_cleaned['problem_tags'].head(5)):
        print(f"{i+1}. {tags}")
    
    # Create standardized 'tags' column for recommendation system
    df_cleaned['tags'] = df_cleaned['problem_tags']

# Clean problem_difficulty column (note: there's a typo in the original - 'dificulty')
if 'problem_dificulty' in df_cleaned.columns:
    print("\nCleaning problem_dificulty column...")
    original_difficulty_nulls = df_cleaned['problem_dificulty'].isnull().sum()
    df_cleaned['problem_difficulty'] = df_cleaned['problem_dificulty'].apply(clean_rating_column)
    
    # Filter out entries with missing difficulty ratings
    before_filter = len(df_cleaned)
    df_cleaned = df_cleaned[df_cleaned['problem_difficulty'].notna()]
    after_filter = len(df_cleaned)
    
    print(f"Original null difficulty ratings: {original_difficulty_nulls}")
    print(f"Filtered out {before_filter - after_filter} entries with missing difficulty ratings")
    print(f"Remaining problems: {after_filter}")
    
    # Create standardized 'rating' column for recommendation system
    df_cleaned['rating'] = df_cleaned['problem_difficulty']

# Clean text columns specific to your dataset
text_columns = ['problem_name', 'problem_id', 'short_id', 'problem_link', 'editorial_link']
for col in text_columns:
    if col in df_cleaned.columns:
        df_cleaned[col] = df_cleaned[col].astype(str).str.strip()
        # Replace 'nan' strings with actual NaN
        df_cleaned[col] = df_cleaned[col].replace('nan', np.nan)

# Clean long text columns
long_text_columns = ['problem_statement', 'problem_solution', 'problem_input', 'problem_output', 'problem_editorial']
for col in long_text_columns:
    if col in df_cleaned.columns:
        df_cleaned[col] = df_cleaned[col].astype(str)
        # Replace 'nan' strings with actual NaN for optional fields
        df_cleaned[col] = df_cleaned[col].replace('nan', np.nan)

# Convert numeric columns
numeric_columns = ['contest_number', 'problem_idx']
for col in numeric_columns:
    if col in df_cleaned.columns:
        df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')

# Remove any remaining rows with critical missing data
critical_columns = ['problem_name', 'problem_difficulty']
for col in critical_columns:
    if col in df_cleaned.columns:
        before_critical = len(df_cleaned)
        df_cleaned = df_cleaned[df_cleaned[col].notna()]
        after_critical = len(df_cleaned)
        if before_critical != after_critical:
            print(f"Removed {before_critical - after_critical} rows with missing {col}")

# Create standardized 'name' column for recommendation system
if 'problem_name' in df_cleaned.columns:
    df_cleaned['name'] = df_cleaned['problem_name']

print(f"\nFinal dataset shape: {df_cleaned.shape}")

# Step 5: Data Analysis and Visualization
print("\n" + "=" * 60)
print("STEP 5: DATA ANALYSIS AND VISUALIZATION")
print("=" * 60)

# Rating distribution
print("Rating distribution:")
print(df_cleaned['rating'].describe())

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Rating distribution histogram
axes[0, 0].hist(df_cleaned['rating'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Distribution of Problem Ratings')
axes[0, 0].set_xlabel('Rating')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].grid(True, alpha=0.3)

# Rating boxplot
axes[0, 1].boxplot(df_cleaned['rating'])
axes[0, 1].set_title('Rating Distribution (Boxplot)')
axes[0, 1].set_ylabel('Rating')
axes[0, 1].grid(True, alpha=0.3)

# Tag analysis
if 'tags' in df_cleaned.columns:
    all_tags = [tag for tags_list in df_cleaned['tags'] for tag in tags_list]
    tag_counts = Counter(all_tags)
    top_tags = dict(tag_counts.most_common(15))
    
    print(f"\nTotal unique tags: {len(tag_counts)}")
    print("Top 15 most common tags:")
    for tag, count in tag_counts.most_common(15):
        print(f"  {tag}: {count}")
    
    # Top tags bar chart
    axes[1, 0].bar(range(len(top_tags)), list(top_tags.values()), color='lightcoral')
    axes[1, 0].set_title('Top 15 Most Common Tags')
    axes[1, 0].set_xlabel('Tags')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_xticks(range(len(top_tags)))
    axes[1, 0].set_xticklabels(list(top_tags.keys()), rotation=45, ha='right')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Number of tags per problem
    tags_per_problem = df_cleaned['tags'].apply(len)
    axes[1, 1].hist(tags_per_problem, bins=range(max(tags_per_problem) + 2), 
                    alpha=0.7, color='lightgreen', edgecolor='black')
    axes[1, 1].set_title('Number of Tags per Problem')
    axes[1, 1].set_xlabel('Number of Tags')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True, alpha=0.3)
    
    print(f"\nTags per problem statistics:")
    print(tags_per_problem.describe())

plt.tight_layout()
plt.show()

# Step 6: Save cleaned data
print("\n" + "=" * 60)
print("STEP 6: SAVING CLEANED DATA")
print("=" * 60)

# Convert tags list back to string representation for CSV storage
df_to_save = df_cleaned.copy()
if 'tags' in df_to_save.columns:
    df_to_save['tags'] = df_to_save['tags'].apply(lambda x: str(x) if x is not None else '[]')
if 'problem_tags' in df_to_save.columns:
    df_to_save['problem_tags'] = df_to_save['problem_tags'].apply(lambda x: str(x) if x is not None else '[]')

# Save to CSV
output_file = "cleaned_problem.csv"
df_to_save.to_csv(output_file, index=False)

print(f"✅ Cleaned dataset saved to {output_file}")
print(f"📊 Final dataset contains {len(df_cleaned)} problems")

# Step 7: Data Quality Summary
print("\n" + "=" * 60)
print("STEP 7: DATA QUALITY SUMMARY")
print("=" * 60)

print("✅ PREPROCESSING COMPLETED SUCCESSFULLY!")
print("\nSummary:")
print(f"- Original dataset: {df_raw.shape[0]} problems")
print(f"- Cleaned dataset: {len(df_cleaned)} problems")
print(f"- Removed: {df_raw.shape[0] - len(df_cleaned)} problems due to missing data")
print(f"- Rating range: {df_cleaned['rating'].min()} - {df_cleaned['rating'].max()}")

if 'tags' in df_cleaned.columns:
    print(f"- Total unique tags: {len(set(tag for tags_list in df_cleaned['tags'] for tag in tags_list))}")
    print(f"- Average tags per problem: {df_cleaned['tags'].apply(len).mean():.2f}")

print(f"\nOutput file: {output_file}")
print("Ready for next milestone: Problem Recommendation System!")
