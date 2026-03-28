"""
Test Suite Configuration for Fashion Marketing Dashboard

This file contains pytest configuration and shared fixtures for testing.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path


@pytest.fixture
def sample_data():
    """Create sample dataset for testing."""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'Price': np.random.uniform(10, 500, n_samples),
        'Rating': np.random.uniform(1, 5, n_samples),
        'Review_Count': np.random.randint(0, 1000, n_samples),
        'User_Age': np.random.randint(18, 80, n_samples),
        'User_Past_Purchases': np.random.randint(0, 20, n_samples),
        'User_Clicks': np.random.randint(0, 50, n_samples),
        'User_Session_Time_s': np.random.uniform(0, 600, n_samples),
        'Impressions': np.random.randint(0, 100, n_samples),
        'Purchase_Flag': np.random.randint(0, 2, n_samples),
        'Purchase_History': np.random.choice(['Above Average', 'Average', 'Low'], n_samples),
        'User_Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Style_Attributes': np.random.choice(['Casual', 'Formal', 'Sporty'], n_samples),
        'Color': np.random.choice(['Black', 'White', 'Blue', 'Red'], n_samples),
        'Season': np.random.choice(['Spring', 'Summer', 'Fall', 'Winter'], n_samples),
    }
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_features():
    """Return list of numeric feature names."""
    return ['Price', 'Rating', 'Review_Count', 'User_Age', 
            'User_Past_Purchases', 'User_Clicks', 'User_Session_Time_s', 'Impressions']


@pytest.fixture
def sample_categorical_features():
    """Return list of categorical feature names."""
    return ['User_Gender', 'Style_Attributes', 'Color', 'Season']


@pytest.fixture
def sample_model():
    """Create a simple mock model for testing."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
    
    # Create a simple trained model
    X = np.random.rand(100, 8)
    y = np.random.choice([0, 1, 2], 100)
    
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)
    
    encoder = LabelEncoder()
    encoder.fit(['Above Average', 'Average', 'Low'])
    
    return {'model': model, 'encoder': encoder}


# Test configuration
def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
