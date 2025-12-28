import streamlit as st
import plotly.express as px
import pandas as pd

def show_eda(df: pd.DataFrame):
    """Display Exploratory Data Analysis plots using Streamlit and Plotly."""

    st.subheader("📊 Dataset Overview")
    st.write(df.describe())

    st.markdown("---")
    st.subheader("📈 Distributions")

    col1, col2 = st.columns(2)

    with col1:
        if 'Glucose' in df.columns:
            fig = px.histogram(df, x='Glucose', nbins=30, title="Glucose Distribution", color='Outcome')
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if 'BMI' in df.columns:
            fig = px.histogram(df, x='BMI', nbins=30, title="BMI Distribution", color='Outcome')
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Correlation Heatmap")

    try:
        corr = df.corr()
        fig_corr = px.imshow(corr, text_auto=True, title="Correlation Matrix", aspect='auto')
        st.plotly_chart(fig_corr, use_container_width=True)
    except Exception as e:
        st.error(f"Error while plotting correlation heatmap: {e}")

    st.markdown("---")
    st.subheader("🧮 Outcome Distribution")

    if 'Outcome' in df.columns:
        fig_pie = px.pie(df, names='Outcome', title="Diabetes Outcome Proportion")
        st.plotly_chart(fig_pie, use_container_width=True)
