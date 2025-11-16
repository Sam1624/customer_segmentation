import streamlit as st
import pandas as pd
from src.data_loader import load_csv
from src.preprocess import basic_preprocess
from src.clustering import kmeans_cluster, dbscan_cluster
from src.viz import plot_pca_scatter, cluster_summary
import joblib
import os
import matplotlib.pyplot as plt 

st.set_page_config(layout="wide", page_title="Customer Segmentation")

st.title("Customer Segmentation — Demo")


uploaded = st.file_uploader("data/Mall_Customers", type=['csv'])
if uploaded is None:
    if not os.path.exists('data/Mall_Customers.csv'):
        st.info("Generate sample data via src/generate_data.py or upload your own CSV.")
        st.stop()
    df = load_csv('data/Mall_Customers.csv')
else:
    df = pd.read_csv(uploaded)

st.subheader("Data preview")
st.dataframe(df.head())


st.sidebar.header("Preprocessing")
default_cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
scale_cols = st.sidebar.multiselect("Select features for clustering (numeric by default):",
                                    options=df.select_dtypes(include=['int64','float64']).columns.tolist(),
                                    default=default_cols)
X, df_clean, cols, scaler = basic_preprocess(df, cols_to_scale=scale_cols)

if not cols:
    st.error("Please select at least one numeric column for clustering.")
    st.stop()

st.sidebar.header("Clustering")
algo = st.sidebar.selectbox("Algorithm", ["KMeans", "DBSCAN"])
if algo == "KMeans":
    k = st.sidebar.slider("Number of clusters (k)", 2, 10, 4)
    if st.sidebar.button("Launch KMeans"):
        labels, model, score = kmeans_cluster(X, k=k)
        st.write(f"Silhouette score: {score}")
        st.subheader("PCA scatter")
        plot_pca_scatter(X, labels, df_original=df_clean)
        st.pyplot(plt)
        st.subheader("Summary")
        st.write(cluster_summary(df_clean, labels, cols))
        joblib.dump((model, scaler, cols), "kmeans_model.joblib")
        st.success("The model is saved in kmeans_model.joblib")
else:
    eps = st.sidebar.slider("eps", 0.1, 5.0, 0.8)
    min_samples = st.sidebar.slider("min_samples", 2, 20, 5)
    if st.sidebar.button("Launch DBSCAN"):
        labels, model, score = dbscan_cluster(X, eps=eps, min_samples=min_samples)
        st.write(f"Silhouette score: {score}")
        st.subheader("PCA scatter")
        plot_pca_scatter(X, labels, df_original=df_clean)
        st.pyplot(plt)
        st.subheader("Summary")
        st.write(cluster_summary(df_clean, labels, cols))