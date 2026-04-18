import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

def plot_correlation(df):
    """Plot correlation heatmap."""
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    return plt

def plot_distributions(df):
    """Plot distribution of key variables."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df['Age'], kde=True, ax=axes[0], color='blue')
    sns.histplot(df['Annual Income (k$)'], kde=True, ax=axes[1], color='red')
    sns.histplot(df['Spending Score (1-100)'], kde=True, ax=axes[2], color='green')
    plt.tight_layout()
    return fig

def plot_clusters_2d(X_scaled, labels, centroids):
    """Visualize clusters in 2D using PCA."""
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    centroids_pca = pca.transform(centroids)
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette='viridis', s=100)
    plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], s=300, c='red', marker='X', label='Centroids')
    plt.title('Customer Segments (PCA Projection)')
    plt.legend()
    return plt
