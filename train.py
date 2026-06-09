
import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestRegressor

# --- Training Logic ---
if __name__ == "__main__":
    train_dir = os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")

    train_path = os.path.join(train_dir, "train.csv")
    df = pd.read_csv(train_path)

    target = "price" if "price" in df.columns else df.columns[-1]
    X = df.drop(columns=[target]).select_dtypes(include=['number'])
    y = df[target]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)

    joblib.dump(model, os.path.join(model_dir, "model.joblib"))

# --- Inference Logic (REQUIRED for Deployment) ---
def model_fn(model_dir):
    """Load the model from the model_dir"""
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    return model
