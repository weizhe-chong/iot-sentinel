import streamlit as st

@st.cache_resource
def get_db_connection():
    """
    Initialise connection to PostgreSQL database.
    """
    return st.connection("postgresql", type="sql")