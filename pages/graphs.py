import streamlit as st
import pandas as pd


st.sidebar.success("Select Any Page from here")
st.set_page_config(page_title="graphs")

st.title("📊 Codeforces Tag-wise Statistics")

file='tags_stat.csv'
df=pd.read_csv(file)
chart1_data=df.set_index('tag')['count']

df=pd.read_csv('avgTags_stat.csv')
chart2_data=df.set_index('tag')['average']

col1, spacer, col2 = st.columns([1,0.2,1])

with col1:
    st.subheader("Problem Count per Tag")
    st.bar_chart(chart1_data, use_container_width=True)
    st.markdown("<br><br>",unsafe_allow_html=True)

with col2:
    st.subheader("Average Rating per Tag")
    st.bar_chart(chart2_data, use_container_width=True)