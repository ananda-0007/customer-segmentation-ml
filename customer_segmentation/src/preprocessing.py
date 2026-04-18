import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_data(file_path):
    """Load the dataset from a CSV file."""
    return pd.read_csv(file_path)

def preprocess_data(df):
    """
    Handle missing values, encode categorical variables, and scale features.
    """
    # Check for missing values
    df = df.dropna()

    # Encode Gender
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])

    # Select features for clustering (Gender, Age, Annual Income, Spending Score)
    features = ['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    X = df[features]

    # Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler, le
