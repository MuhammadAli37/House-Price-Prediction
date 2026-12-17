import os
import joblib
import pandas as pd
import numpy as np

def predict_price(input_data):
    """
    Predicts house price using the trained model and preprocessor.
    
    Args:
        input_data (dict): A dictionary containing the features.
        
    Returns:
        float: Predicted price.
        str: Name of the model used.
    """
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    
    model_path = os.path.join(models_dir, 'best_model.pkl')
    preprocessor_path = os.path.join(models_dir, 'preprocessor.pkl')
    info_path = os.path.join(models_dir, 'model_info.txt')
    
    if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
        raise FileNotFoundError("Model or preprocessor not found. Please run train.py first.")
        
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    
    with open(info_path, 'r') as f:
        model_name = f.read().strip()
        
    # Convert input dict to DataFrame
    df = pd.DataFrame([input_data])
    
    # Preprocess
    df_processed = preprocessor.transform(df)
    
    # Predict
    prediction = model.predict(df_processed)[0]
    
    return prediction, model_name

