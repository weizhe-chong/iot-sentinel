import streamlit as st
from st_supabase_connection import SupabaseConnection

@st.cache_resource
def get_db_connection():
    """
    Initialise connection to PostgreSQL database.
    """
    # return st.connection("postgresql", type="sql")
    return st.connection("supabase", type=SupabaseConnection)