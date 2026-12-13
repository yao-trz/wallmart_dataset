import streamlit as st

pages = [
    st.Page(
        page="exploratory_analysis.py",
        title="Analyse Exploratoire",
        icon=":material/data_exploration:",
    ),
    st.Page(
        page="statistical_analysis.py",
        title="Modélisation",
        icon=":material/scatter_plot:",
    ),
    st.Page(
        page="recommendation_analysis.py",
        title="Recommandations",
        icon=":material/recommend:",
    ),
]

app = st.navigation(pages, position="top")

app.run()