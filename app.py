import streamlit as st

st.header("MalDetect")
pg = st.navigation([st.Page("ResearchResults.py"), st.Page("MalwareAnalyzer.py")])
pg.run()
