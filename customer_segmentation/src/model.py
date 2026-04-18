from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

def find_optimal_clusters(X_scaled, max_k=10):
    """Determine the optimal number of clusters using Elbow Method and Silhouette Score."""
    inertia = []
    silhouette_scores = []
    
    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertia.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
        
    return inertia, silhouette_scores

def train_model(X_scaled, n_clusters):
    """Train the K-Means model with fixed clusters."""
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    model.fit(X_scaled)
    return model

def predict_segment(model, scaler, input_data):
    """Predict the cluster for a new data point."""
    input_scaled = scaler.transform(np.array(input_data).reshape(1, -1))
    return model.predict(input_scaled)[0]
