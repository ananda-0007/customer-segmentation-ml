import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from sklearn.metrics import silhouette_score

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import load_data, preprocess_data
from src.model import train_model, predict_segment, find_optimal_clusters
from src.visualization import plot_distributions, plot_clusters_2d, plot_correlation

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("📊 Customer Segmentation Using K-Means")
st.markdown("""
This application uses machine learning to segment customers based on their 
Gender, Age, Annual Income, and Spending Score.
""")

# Fix hardcoded path using os.path.join
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "Mall_Customers.csv")

def interpret_cluster(cluster):
    """Provides human-readable descriptions for each cluster segment."""
    descriptions = {
        0: "Low income, low spending",
        1: "High income, high spending",
        2: "Average customers",
        3: "High income, low spending",
        4: "Low income, high spending"
    }
    return descriptions.get(cluster, "General segment")

if os.path.exists(data_path):
    # Load and process data
    df = load_data(data_path)
    X_scaled, scaler, le = preprocess_data(df)
    
    # Sidebar clustering controls
    st.sidebar.header("⚙️ Model Configuration")
    n_clusters = st.sidebar.slider("Number of Clusters (k)", 2, 8, 5)
    
    # Train model
    model = train_model(X_scaled, n_clusters)
    df['Cluster'] = model.labels_
    
    # Calculate Silhouette Score
    score = silhouette_score(X_scaled, model.labels_)
    
    # Display Score in Sidebar
    st.sidebar.divider()
    st.sidebar.write(f"**Silhouette Score:** {score:.2f}")
    st.sidebar.write(f"**Inertia (WCSS):** {model.inertia_:.2f}")

    # Dashboard layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📈 Customer Distribution")
        fig_dist = plot_distributions(df)
        st.pyplot(fig_dist)
        
        st.subheader("🔗 Feature Correlation")
        fig_corr = plot_correlation(df)
        st.pyplot(fig_corr)
        
    with col2:
        st.subheader("📍 Cluster Visualization (PCA)")
        fig_clusters = plot_clusters_2d(X_scaled, model.labels_, model.cluster_centers_)
        st.pyplot(fig_clusters)
        
        st.subheader("📐 Elbow Method (Optimal K)")
        inertia_list, silhouette_list = find_optimal_clusters(X_scaled)
        
        # Explicit Elbow Method Implementation
        fig_elbow, ax = plt.subplots()
        ax.plot(range(2, 11), inertia_list, marker='o', linestyle='-', color='#1f77b4')
        ax.set_title("Elbow Method (WCSS)")
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_ylabel("Inertia")
        ax.grid(True, linestyle='--', alpha=0.6)
        st.pyplot(fig_elbow)
    
    # Prediction Section
    st.divider()
    st.header("🔮 Individual Prediction")
    c1, c2, c3, c4 = st.columns(4)
    
    with c1:
        gender_input = st.selectbox("Gender", le.classes_)
    with c2:
        input_age = st.number_input("Age", 18, 100, 30)
    with c3:
        input_income = st.number_input("Annual Income (k$)", 10, 200, 50)
    with c4:
        input_spending = st.number_input("Spending Score (1-100)", 1, 100, 50)
        
    if st.button("Predict Segment"):
        # Encode gender
        gender_encoded = le.transform([gender_input])[0]
        # Predict using all features: Gender, Age, Income, Spending
        prediction = predict_segment(model, scaler, [gender_encoded, input_age, input_income, input_spending])
        # Show result with interpretation as requested
        st.success(f"Segment {prediction} → {interpret_cluster(prediction)}")
        
    st.subheader("📋 Data Preview")
    st.dataframe(df.head(10))

else:
    st.error(f"Dataset not found at: {data_path}")
