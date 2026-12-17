import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from preprocessing import get_preprocessor

def generate_synthetic_data(filepath):
    """Generates a synthetic house price dataset if it doesn't exist."""
    print("Generating synthetic dataset...")
    np.random.seed(42)
    n_samples = 1000
    
    locations = ['Downtown', 'Suburbs', 'Rural', 'Uptown']
    property_types = ['Apartment', 'House', 'Condo', 'Townhouse']
    
    data = {
        'Location': np.random.choice(locations, n_samples),
        'Bedrooms': np.random.randint(1, 6, n_samples),
        'Bathrooms': np.random.randint(1, 4, n_samples),
        'Area_SQFT': np.random.randint(500, 5000, n_samples),
        'Floors': np.random.randint(1, 4, n_samples),
        'Year_Built': np.random.randint(1950, 2023, n_samples),
        'Parking_Spaces': np.random.randint(0, 4, n_samples),
        'Property_Type': np.random.choice(property_types, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Simple pricing logic based on features
    base_price = 50000
    price_factors = {
        'Location': {'Downtown': 150000, 'Uptown': 100000, 'Suburbs': 50000, 'Rural': 10000},
        'Property_Type': {'House': 100000, 'Townhouse': 70000, 'Condo': 50000, 'Apartment': 30000}
    }
    
    prices = (base_price + 
              df['Bedrooms'] * 25000 +
              df['Bathrooms'] * 20000 +
              df['Area_SQFT'] * 150 +
              df['Floors'] * 15000 +
              (df['Year_Built'] - 1950) * 1000 +
              df['Parking_Spaces'] * 10000 +
              df['Location'].map(price_factors['Location']) +
              df['Property_Type'].map(price_factors['Property_Type']))
    
    # Add some noise
    noise = np.random.normal(0, 25000, n_samples)
    df['Price'] = prices + noise
    
    df.to_csv(filepath, index=False)
    print(f"Dataset saved to {filepath}")
    return df

def train_models():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'house_prices.csv')
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    
    if not os.path.exists(data_path):
        df = generate_synthetic_data(data_path)
    else:
        df = pd.read_csv(data_path)
        
    print(f"Loaded dataset with shape: {df.shape}")
    
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    numerical_cols = ['Bedrooms', 'Bathrooms', 'Area_SQFT', 'Floors', 'Year_Built', 'Parking_Spaces']
    categorical_cols = ['Location', 'Property_Type']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    preprocessor = get_preprocessor(numerical_cols, categorical_cols)
    
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_r2 = -float('inf')
    best_model_name = ""
    
    print("\nTraining models...")
    for name, model in models.items():
        model.fit(X_train_processed, y_train)
        y_pred = model.predict(X_test_processed)
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        print(f"--- {name} ---")
        print(f"MAE:  ${mae:,.2f}")
        print(f"RMSE: ${rmse:,.2f}")
        print(f"R2:   {r2:.4f}\n")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_model_name = name
            
    print(f"Best Model: {best_model_name} with R2 = {best_r2:.4f}")
    
    # Save the best model and preprocessor
    joblib.dump(best_model, os.path.join(models_dir, 'best_model.pkl'))
    joblib.dump(preprocessor, os.path.join(models_dir, 'preprocessor.pkl'))
    
    # Save model info
    with open(os.path.join(models_dir, 'model_info.txt'), 'w') as f:
        f.write(best_model_name)
        
    print("Model and preprocessor saved successfully.")

if __name__ == "__main__":
    train_models()

