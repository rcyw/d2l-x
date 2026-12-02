import streamlit as st
import numpy as np
import sympy as sp
from sympy import symbols, lambdify, sympify, parse_expr
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pandas as pd

# Import pages
from pages.plot_2d import render_plot_2d_page
from pages.plot_3d import render_plot_3d_page
from pages.calculator import render_calculator_page
from pages.calculus_page import render_calculus_page

# Initialize session state if needed
if "history" not in st.session_state:
    st.session_state.history = []

# Set page config
st.set_page_config(
    page_title="Math Visualizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a Bug": None,
        "About": "Math Visualizer - Interactive tool for mathematical visualization"
    }
)

# Hide file navigation in sidebar
hide_file_nav = """
<style>
div[data-testid="stSidebarNav"] {display: none !important;}
</style>
"""
st.markdown(hide_file_nav, unsafe_allow_html=True)

# Add custom CSS
st.markdown("""
<style>
    .stMain .stMainBlockContainer {
        padding-top: 1rem;
    }
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
    h1, h2, h3 {
        color: #1e3a8a;
    }
    .stButton>button {
        background-color: #1e3a8a;
        color: white;
        border-radius: 8px;
    }
    .stButton>button:hover {
        background-color: #1e5a8a;
        color: white;
        border: 1px solid #1e3a8a;
        border-radius: 8px;
    }
            
    .stButton>button:focus  {
        background-color: #1e7a8a !important;
        color: white !important;
        border: 1px solid #1e7a8a !important;
    }
            
    .stExpander {
        border-radius: 8px;
        border: 1px solid #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar title
st.sidebar.title("Math Visualizer")
st.sidebar.markdown("An interactive tool for visualizing mathematical concepts and expressions")



# Sidebar navigation with improved formatting
st.sidebar.subheader("Navigation")

# Use selectbox to get the current page
page = st.sidebar.selectbox(
    "Select a function:",
    ["2D Function Plotting", "3D Function Plotting", "Calculator", "Calculus"],
    key="page_selector"
)

# Recent expressions history section
st.sidebar.markdown("---")
st.sidebar.subheader("Recent Expressions")

# Display history
if "history" in st.session_state and st.session_state.history:
    history_reversed = list(reversed(st.session_state.history))
    for i, expr in enumerate(history_reversed[:5]):
        st.sidebar.code(expr, language="python")
else:
    st.sidebar.info("No expressions yet. Start plotting to build history!")

# Render selected page
if page == "2D Function Plotting":
    render_plot_2d_page()
elif page == "3D Function Plotting":
    render_plot_3d_page()
elif page == "Calculator":
    render_calculator_page()
elif page == "Calculus":
    render_calculus_page()

# Footer
st.sidebar.markdown("---")
st.sidebar.info(
    """
    **Math Visualizer** is designed to help students, 
    teachers, and researchers understand mathematical 
    concepts through interactive visualization.
    """
) 