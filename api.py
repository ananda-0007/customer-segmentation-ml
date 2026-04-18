import sys
import os
import logging
import threading

# Lazy imports for ML packages
# We will check availability inside a thread

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import Flask immediately as we expect bootstrap has handled it
try:
    from flask import Flask, request, jsonify
    from flask_cors import CORS
except ImportError:
    # Fallback if bootstrap failed or was skipped
    print("CRITICAL: Flask not found. Backend will not start.")
    sys.exit(1)

app = Flask(__name__)
CORS(app)

# Global status and state
init_status = "pending_dependencies"
model = None
scaler = None
le = None
X_scaled = None
error_msg = None

def worker_init():
    global init_status, model, scaler, le, X_scaled, error_msg
    try:
        init_status = "installing_ml_libraries"
        logger.info("Worker: Installing heavy ML libraries (pandas, sklearn)...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas", "scikit-learn", "numpy"])
        
        init_status = "loading_modules"
        logger.info("Worker: Importing ML modules...")
        
        # Add project dir to path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.join(current_dir, 'customer_segmentation')
        sys.path.append(project_dir)
        
        from src.preprocessing import load_data, preprocess_data
        from src.model import train_model, predict_segment
        
        init_status = "training_initial_model"
        logger.info("Worker: Training initial model...")
        
        DATA_PATH = os.path.join(project_dir, 'data', 'Mall_Customers.csv')
        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError(f"Dataset missing at {DATA_PATH}")
            
        df = load_data(DATA_PATH)
        X_scaled, scaler, le = preprocess_data(df)
        model = train_model(X_scaled, n_clusters=5)
        
        init_status = "ready"
        logger.info("Worker: Backend is fully operational.")
    except Exception as e:
        error_msg = str(e)
        init_status = "failed"
        logger.error(f"Worker Error: {e}")

@app.route('/health')
def health():
    return jsonify({
        "status": init_status,
        "error": error_msg,
        "ready": init_status == "ready"
    })

@app.route('/clustering', methods=['POST', 'GET'])
def clustering():
    if init_status != "ready":
        return jsonify({
            "error": "The Machine Learning engine is still warming up.",
            "status": init_status,
            "progress": error_msg or "Downloading dependencies..."
        }), 503
    
    try:
        # Import inside function to be safe
        from src.model import train_model
        data = request.get_json() or {}
        k = int(data.get('n_clusters', 5))
        temp_model = train_model(X_scaled, n_clusters=k)
        return jsonify({
            "labels": temp_model.labels_.tolist(),
            "centroids": temp_model.cluster_centers_.tolist(),
            "inertia": float(temp_model.inertia_)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    if init_status != "ready":
        return jsonify({"error": "Engine warming up"}), 503
    try:
        from src.model import predict_segment
        data = request.get_json()
        gender_encoded = le.transform([data['gender']])[0]
        input_data = [gender_encoded, float(data['age']), float(data['income']), float(data['spending'])]
        cluster = predict_segment(model, scaler, input_data)
        return jsonify({"cluster": int(cluster)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Start the background installer/trainer
    threading.Thread(target=worker_init, daemon=True).start()
    
    # Run the server on port 5000 immediately
    app.run(host='0.0.0.0', port=5000)
