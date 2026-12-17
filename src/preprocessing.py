import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def get_preprocessor(numerical_cols, categorical_cols):
    """
    Creates a scikit-learn ColumnTransformer for preprocessing data.
    
    Args:
        numerical_cols: List of numerical column names.
        categorical_cols: List of categorical column names.
        
    Returns:
        ColumnTransformer: A preprocessor object.
    """
    # Pipeline for numerical features: impute missing values with median, then scale
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Pipeline for categorical features: impute with most frequent, then one-hot encode
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine both pipelines into a single preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numerical_cols),
            ('cat', cat_pipeline, categorical_cols)
        ])

    return preprocessor

