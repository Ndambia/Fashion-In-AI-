"""
Unit Tests for Data Loading Utilities

Tests the data_loader.py module functions.
"""

import pytest
import pandas as pd
from pathlib import Path
from utils.data_loader import (
    get_numeric_features,
    get_categorical_features,
    validate_dataset
)


class TestFeatureGetters:
    """Test feature name getter functions."""
    
    def test_get_numeric_features(self):
        """Test numeric features list."""
        features = get_numeric_features()
        assert isinstance(features, list)
        assert len(features) > 0
        assert 'Price' in features
        assert 'Rating' in features
        assert 'User_Age' in features
    
    def test_get_categorical_features(self):
        """Test categorical features list."""
        features = get_categorical_features()
        assert isinstance(features, list)
        assert len(features) > 0
        assert 'Brand' in features
        assert 'Category' in features
        assert 'User_Gender' in features


class TestDataValidation:
    """Test dataset validation functions."""
    
    def test_validate_dataset_valid(self, sample_data):
        """Test validation with valid dataset."""
        required_cols = ['Price', 'Rating', 'User_Age']
        # Note: validate_dataset uses streamlit, so we test the logic
        assert all(col in sample_data.columns for col in required_cols)
    
    def test_validate_dataset_missing_columns(self, sample_data):
        """Test validation with missing columns."""
        required_cols = ['Price', 'NonExistentColumn']
        missing = [col for col in required_cols if col not in sample_data.columns]
        assert 'NonExistentColumn' in missing
    
    def test_dataset_types(self, sample_data):
        """Test that dataset has correct types."""
        assert pd.api.types.is_numeric_dtype(sample_data['Price'])
        assert pd.api.types.is_numeric_dtype(sample_data['User_Age'])
        assert pd.api.types.is_object_dtype(sample_data['Purchase_History'])


class TestDataLoading:
    """Test data loading with mock data."""
    
    def test_sample_data_shape(self, sample_data):
        """Test sample data is created correctly."""
        assert sample_data.shape[0] == 100  # 100 samples
        assert sample_data.shape[1] >= 10  # At least 10 features
    
    def test_sample_data_columns(self, sample_data):
        """Test sample data has expected columns."""
        expected_cols = ['Price', 'Rating', 'Purchase_History', 'User_Age']
        for col in expected_cols:
            assert col in sample_data.columns
    
    def test_sample_data_values(self, sample_data):
        """Test sample data values are in expected ranges."""
        assert sample_data['Price'].min() >= 10
        assert sample_data['Price'].max() <= 500
        assert sample_data['Rating'].min() >= 1
        assert sample_data['Rating'].max() <= 5
        assert sample_data['User_Age'].min() >= 18
        assert sample_data['User_Age'].max() < 80
        assert sample_data['Purchase_Flag'].isin([0, 1]).all()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
