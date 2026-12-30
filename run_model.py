import argparse
import json
from pathlib import Path
import numpy as np
import joblib
MODEL_PATH=Path("artifacts/model.pkl")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True,help='Featurre list as json string .Example :"[5,1,3,5,1,4,0,2]"')
    args=parser.parse_args()

    try:
        features=json.loads(args.input)
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON input. Please provide a valid JSON string.")
    X=np.array(features).reshape(1,-1)
    model=load_model()
    prediction=model.predict(X)
    print(f"Prediction: {prediction[0]}")
if __name__ == "__main__":
    main()