import streamlit as st
import pandas as pd
import ast
import os

# Load dataset (cached for performance)
df = pd.read_csv('cleaned_problem.csv')
df['problem_tags']=df['problem_tags'].apply(ast.literal_eval)

# Extract all unique tags from the dataset
st.sidebar.success("Select Any Page from here")
all_tags = sorted({tag for tags in df['problem_tags'] for tag in tags})

st.set_page_config(page_title="Tag Progression Path Generator", layout="centered")
st.title("📈 Codeforces Tag Path Generator")
st.markdown("Select a tag to generate a level-up problem path and download it as CSV.")

# Sidebar inputs
selected_tag = st.selectbox("Choose a tag", all_tags)
num_problems = st.slider("Number of problems in the path", min_value=3, max_value=10, value=5)

if st.button("Generate Path"):
    tag_problems = df[df['problem_tags'].apply(lambda tags: selected_tag in tags)]
    tag_problems_sorted = tag_problems.sort_values(by='rating')
    progression_path = tag_problems_sorted.head(num_problems)

    if progression_path.empty:
        st.warning("No problems found for this tag.")
    else:
        # Show preview
        st.subheader(f"Top {num_problems} problems for tag: `{selected_tag}`")
        st.dataframe(progression_path[['problem_name', 'rating', 'problem_tags']])

        file_name = f"{selected_tag}_path.csv"
        tag_problems_sorted.to_csv(file_name, index=False)

