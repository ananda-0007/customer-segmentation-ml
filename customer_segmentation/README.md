# Customer Segmentation Using K-Means Clustering

## Project Overview
This project performs customer segmentation for a retail mall using K-Means clustering. By analyzing features such as Age, Annual Income, and Spending Score, we identify distinct groups of customers to enable targeted marketing strategies.

## Features
- **Data Preprocessing**: Handling missing values and feature scaling.
- **Exploratory Data Analysis (EDA)**: Understanding distributions and correlations.
- **K-Means Clustering**: Implementation of the K-Means algorithm.
- **Cluster Evaluation**: Determining optimal clusters using the Elbow Method and Silhouette Score.
- **Interactive Dashboard**: A Streamlit-based web application for visualization and real-time prediction.

## Technologies Used
- **Python 3.x**
- **Scikit-Learn** (ML Logic)
- **Pandas/Numpy** (Data Manipulation)
- **Matplotlib/Seaborn** (Visualization)
- **Streamlit** (Web Interface)

## Installation & Running

### 1. Clone the repository
```bash
git clone <repository-url>
cd customer_segmentation
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```bash
streamlit run app/app.py
```

## Dashboard Screenshots
*Visualizations include Cluster scatter plots with centroids, distribution histograms, and an interactive prediction form.*

## Deployment Note
In the AI Studio environment, the main interactive experience is provided via the React-based dashboard in the `src/` folder for immediate preview. The Python files are provided as a complete reference for production ML pipelines.
