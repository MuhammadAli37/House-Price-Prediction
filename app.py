import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as st_sns
from src.prediction import predict_price
import joblib

st.set_page_config(page_title="AI House Price Predictor", layout="wide", page_icon="🏠")

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'house_prices.csv')

def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Predict Price", "Dataset Analysis", "Model Performance"])
    
    df = load_data()

    if page == "Home":
        st.title("🏠 AI House Price Prediction System")
        st.markdown("""
        Welcome to the AI House Price Prediction System! 
        
        This application uses machine learning to predict house prices based on various property features.
        
        ### Navigation:
        - **Predict Price**: Enter property details to get an estimated market value.
        - **Dataset Analysis**: Explore the dataset used for training the AI models.
        - **Model Performance**: See how the different models compare.
        
        *Note: If models are not trained yet, please run `python src/train.py` from the terminal.*
        """)
        
    elif page == "Predict Price":
        st.title("Predict House Price")
        
        st.markdown("Enter the details of the property below:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            location = st.selectbox("Location", ["Downtown", "Suburbs", "Rural", "Uptown"])
            property_type = st.selectbox("Property Type", ["Apartment", "House", "Condo", "Townhouse"])
            bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
            bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)
            
        with col2:
            area_sqft = st.number_input("Area (Square Footage)", min_value=100, max_value=20000, value=1500)
            floors = st.number_input("Number of Floors", min_value=1, max_value=5, value=1)
            year_built = st.number_input("Year Built", min_value=1800, max_value=2024, value=2000)
            parking = st.number_input("Parking Spaces", min_value=0, max_value=10, value=1)
            
        if st.button("Predict House Price", type="primary"):
            input_data = {
                'Location': location,
                'Property_Type': property_type,
                'Bedrooms': bedrooms,
                'Bathrooms': bathrooms,
                'Area_SQFT': area_sqft,
                'Floors': floors,
                'Year_Built': year_built,
                'Parking_Spaces': parking
            }
            
            try:
                prediction, model_name = predict_price(input_data)
                
                st.success("Prediction Successful!")
                
                st.metric("Estimated Price", f"${prediction:,.2f}")
                
                st.info(f"Model used: **{model_name}**")
                
                # Confidence range mock
                lower_bound = prediction * 0.9
                upper_bound = prediction * 1.1
                st.caption(f"Estimated Range: ${lower_bound:,.2f} - ${upper_bound:,.2f}")
                
            except Exception as e:
                st.error(f"Error during prediction: {e}")
                st.warning("Did you run `python src/train.py` to train the models?")
                
    elif page == "Dataset Analysis":
        st.title("Dataset Analysis")
        
        if df is not None:
            st.subheader("Dataset Overview")
            st.dataframe(df.head())
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Samples", df.shape[0])
            col2.metric("Features", df.shape[1] - 1)
            col3.metric("Average Price", f"${df['Price'].mean():,.0f}")
            
            st.subheader("Feature Distributions")
            feature = st.selectbox("Select a feature to visualize", df.columns.drop('Price'))
            
            fig, ax = plt.subplots(figsize=(10, 4))
            if df[feature].dtype == 'object':
                df[feature].value_counts().plot(kind='bar', ax=ax, color='skyblue')
            else:
                df[feature].plot(kind='hist', bins=30, ax=ax, color='skyblue', edgecolor='black')
            ax.set_title(f'Distribution of {feature}')
            st.pyplot(fig)
            
            st.subheader("Price vs Feature")
            scatter_feature = st.selectbox("Select a numerical feature", df.select_dtypes(include=[np.number]).columns.drop('Price'))
            fig2, ax2 = plt.subplots(figsize=(10, 4))
            ax2.scatter(df[scatter_feature], df['Price'], alpha=0.5)
            ax2.set_xlabel(scatter_feature)
            ax2.set_ylabel('Price')
            st.pyplot(fig2)
            
        else:
            st.error("Dataset not found. Please run the training script first.")
            
    elif page == "Model Performance":
        st.title("Model Performance")
        st.markdown("Train the models in the backend by running `python src/train.py` to view evaluation results here. For now, this is a placeholder if actual evaluation metrics aren't logged continuously.")
        
        model_info_path = os.path.join(os.path.dirname(__file__), 'models', 'model_info.txt')
        if os.path.exists(model_info_path):
            with open(model_info_path, 'r') as f:
                best_model = f.read().strip()
            st.success(f"Best model currently deployed: **{best_model}**")
            
            st.markdown("Feature importance can be visualized here if tree-based models were saved with feature names. Currently, the preprocessor transforms features into an array.")
            
        else:
            st.warning("No trained model found.")

if __name__ == "__main__":
    main()

