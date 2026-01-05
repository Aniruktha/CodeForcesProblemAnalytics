# milestone3.py
import pandas as pd
import ast
import streamlit as st

st.sidebar.success("Select Any Page from here")
st.set_page_config(page_title="recommendation")

@st.cache_data
def load_data():
    df = pd.read_csv('cleaned_problem.csv')
    df['problem_tags'] = df['problem_tags'].apply(ast.literal_eval)
    df['rating'] = pd.to_numeric(df['problem_dificulty'], errors='coerce')
    df = df[df['rating'].notnull()]  # remove NaN ratings
    return df

def recommend_problems(df, max_rating_solved, preferred_tags):
    recommended = df[
        (df['rating'] > max_rating_solved) &
        (df['rating'] <= max_rating_solved + 200) &
        (df['problem_tags'].apply(lambda tags: any(tag in tags for tag in preferred_tags)))
    ]
    return recommended.sort_values('rating').head(5)

# Streamlit UI
st.title("📘 Codeforces Problem Recommender")

df = load_data()

st.sidebar.header("User Input")
max_rating = st.sidebar.slider("Your max solved rating", 800, 2400, 1200)
tag_input = st.sidebar.text_input("Enter preferred tags (comma-separated)", "greedy,dp")

preferred_tags = [tag.strip() for tag in tag_input.split(",") if tag.strip()]

if st.sidebar.button("Recommend Problems"):
    results = recommend_problems(df, max_rating, preferred_tags)

    if results.empty:
        st.warning("No matching problems found. Try changing the tags or rating range.")
    else:
        st.success(f"Top 5 Recommended Problems:")
        for _, row in results.iterrows():
            st.markdown(f"[{row['problem_name']}]({row['problem_link']})** — Rating: {int(row['rating'])}, Tags: {', '.join(row['problem_tags'])}")