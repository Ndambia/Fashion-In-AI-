"""
Data Loading Utilities for Fashion Marketing Dashboard

This module provides functions to load datasets and trained ML models
with caching for performance optimization.
"""

import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Tuple, Optional
import streamlit as st

# Paths
DATA_DIR = Path('.')
MODEL_DIR = Path('ml_pipeline_outputs')


@st.cache_data
def load_dataset(data_path: str = 'synthetic_dataset.csv') -> pd.DataFrame:
    """
    Load the synthetic dataset used for training.
    
    Args:
        data_path: Path to the CSV file
        
    Returns:
        DataFrame with the dataset
    """
    try:
        df = pd.read_csv(data_path)
        print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        st.error(f"Dataset not found at {data_path}")
        return pd.DataFrame()


@st.cache_resource
def load_models() -> Dict:
    """
    Load all trained ML models and supporting artifacts.
    
    Returns:
        Dictionary containing models and encoder
    """
    models = {}
    
    try:
        # Load Random Forest baseline
        rf_path = MODEL_DIR / 'rf_clf_pipeline.joblib'
        if rf_path.exists():
            models['rf_baseline'] = joblib.load(rf_path)
            print("✓ Loaded Random Forest baseline")
            
        # Load Best Random Forest
        best_rf_path = MODEL_DIR / 'rf_best_pipeline.joblib'
        if best_rf_path.exists():
            models['rf_best'] = joblib.load(best_rf_path)
            print("✓ Loaded Best Random Forest")
            
        # Load XGBoost
        xgb_path = MODEL_DIR / 'xgb_clf_pipeline.joblib'
        if xgb_path.exists():
            models['xgboost'] = joblib.load(xgb_path)
            print("✓ Loaded XGBoost")
            
        # Load Regression model
        reg_path = MODEL_DIR / 'rf_reg_pipeline.joblib'
        if reg_path.exists():
            models['regression'] = joblib.load(reg_path)
            print("✓ Loaded Regression model")
            
        # Load Label Encoder
        encoder_path = MODEL_DIR / 'label_encoder.joblib'
        if encoder_path.exists():
            models['label_encoder'] = joblib.load(encoder_path)
            print("✓ Loaded Label Encoder")
            
    except Exception as e:
        st.error(f"Error loading models: {e}")
    
    return models


@st.cache_data
def load_feature_importance() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load feature importance CSVs.
    
    Returns:
        Tuple of (feature importance DataFrame, permutation importance DataFrame)
    """
    feat_imp = pd.DataFrame()
    perm_imp = pd.DataFrame()
    
    try:
        feat_imp_path = MODEL_DIR / 'rf_feature_importances.csv'
        if feat_imp_path.exists():
            feat_imp = pd.read_csv(feat_imp_path, index_col=0)
            
        perm_imp_path = MODEL_DIR / 'rf_permutation_importances.csv'
        if perm_imp_path.exists():
            perm_imp = pd.read_csv(perm_imp_path, index_col=0)
            
    except Exception as e:
        st.error(f"Error loading feature importances: {e}")
    
    return feat_imp, perm_imp


@st.cache_data
def load_model_card() -> Dict:
    """
    Load model card JSON with metadata.
    
    Returns:
        Dictionary with model metadata
    """
    try:
        import json
        card_path = MODEL_DIR / 'model_card.json'
        if card_path.exists():
            with open(card_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        st.error(f"Error loading model card: {e}")
    
    return {}


def validate_dataset(df: pd.DataFrame, required_columns: list) -> bool:
    """
    Validate that dataset has required columns.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        
    Returns:
        True if valid, False otherwise
    """
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
        return False
    return True


def get_numeric_features() -> list:
    """Get list of numeric feature names."""
    return [
        'Price', 'Rating', 'Review_Count', 'Description_Score', 'Total_Sizes',
        'Available_Sizes_Count', 'Size_Availability_Ratio', 'User_Age',
        'User_Past_Purchases', 'User_Clicks', 'User_Session_Time_s', 'Impressions'
    ]


def get_categorical_features() -> list:
    """Get list of categorical feature names."""
    return [
        'Brand', 'Category', 'Style_Attributes', 'Color', 'Season',
        'Time_Period_Highest_Purchase', 'Customer_Reviews', 'Social_Media_Comments',
        'feedback', 'Fashion_Magazines', 'Fashion_Influencers', 'User_Gender'
    ]


def clear_cache():
    """Clear all cached data and resources."""
    st.cache_data.clear()
    st.cache_resource.clear()


if __name__ == '__main__':
    # Test loading
    print("Testing data loading utilities...")
    
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")
    
    models = load_models()
    print(f"Loaded {len(models)} model artifacts")
    
    feat_imp, perm_imp = load_feature_importance()
    print(f"Feature importance: {len(feat_imp)} features")
    
    card = load_model_card()
    print(f"Model card: {len(card)} keys")
    
    print("\n✓ All utilities working correctly!")
