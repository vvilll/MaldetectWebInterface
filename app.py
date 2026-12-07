import streamlit as st

st.header("MalDetect")
pg = st.navigation([st.Page("Research Results.py"), st.Page("Malware Analyzer.py")])
pg.run()