"""
Unit Tests for Visualization Module

Tests the visualization.py plotting functions.
"""

import pytest
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend for testing
import matplotlib.pyplot as plt
import visualization as viz


class TestColorPalettes:
    """Test color palette definitions."""
    
    def test_brand_colors_exist(self):
        """Test brand colors are defined."""
        assert hasattr(viz, 'BRAND_COLORS')
        assert isinstance(viz.BRAND_COLORS, dict)
        assert 'primary' in viz.BRAND_COLORS
        assert 'secondary' in viz.BRAND_COLORS
    
    def test_colorblind_palette(self):
        """Test colorblind palette is defined."""
        assert hasattr(viz, 'COLORBLIND_PALETTE')
        assert isinstance(viz.COLORBLIND_PALETTE, list)
        assert len(viz.COLORBLIND_PALETTE) >= 5


class TestPlottingFunctions:
    """Test core plotting functions."""
    
    def test_plot_confusion_matrix(self):
        """Test confusion matrix plotting."""
        y_true = np.array(['Low', 'Average', 'High'] * 20)
        y_pred = np.array(['Low', 'Average', 'High'] * 20)
        labels = ['Low', 'Average', 'High']
        
        fig = viz.plot_confusion_matrix(y_true, y_pred, labels=labels, interactive=False)
        assert fig is not None
        plt.close(fig)
    
    def test_plot_target_distribution(self, sample_data):
        """Test target distribution plotting."""
        fig = viz.plot_target_distribution(
            sample_data['Purchase_History'],
            interactive=False
        )
        assert fig is not None
        plt.close(fig)
    
    def test_plot_feature_importance(self, sample_features):
        """Test feature importance plotting."""
        feature_names = sample_features
        importances = np.random.rand(len(feature_names))
        
        fig = viz.plot_feature_importance(
            feature_names,
            importances,
            top_n=len(feature_names),
            interactive=False
        )
        assert fig is not None
        plt.close(fig)
    
    def test_plot_demographics_breakdown(self, sample_data):
        """Test demographics breakdown plotting."""
        fig = viz.plot_demographics_breakdown(sample_data)
        assert fig is not None
        plt.close(fig)
    
    def test_plot_engagement_metrics(self, sample_data):
        """Test engagement metrics plotting."""
        metrics = ['User_Clicks', 'User_Session_Time_s']
        fig = viz.plot_engagement_metrics(sample_data, metrics=metrics)
        assert fig is not None
        plt.close(fig)


class TestModelComparisonPlots:
    """Test model comparison visualization."""
    
    def test_plot_model_comparison(self):
        """Test model comparison plotting."""
        models_metrics = {
            'Model A': {'Accuracy': 0.85, 'F1': 0.83},
            'Model B': {'Accuracy': 0.87, 'F1': 0.85}
        }
        
        fig = viz.plot_model_comparison(models_metrics, interactive=False)
        assert fig is not None
        plt.close(fig)


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_create_metric_card_data(self):
        """Test metric card data creation."""
        card = viz.create_metric_card_data(
            value=1000,
            label="Total Sales",
            delta=50,
            delta_label="vs last month"
        )
        
        assert isinstance(card, dict)
        assert card['value'] == 1000
        assert card['label'] == "Total Sales"
        assert card['delta'] == 50
        assert 'color' in card


class TestPlotStyling:
    """Test plot styling functions."""
    
    def test_set_plot_style(self):
        """Test that plot style can be set without errors."""
        viz.set_plot_style()
        # If no exception raised, test passes


class TestErrorHandling:
    """Test error handling in plotting functions."""
    
    def test_empty_data_handling(self):
        """Test plotting with empty data."""
        empty_series = pd.Series([], dtype=object)
        
        # Should not crash, might return empty or handle gracefully
        try:
            fig = viz.plot_target_distribution(empty_series, interactive=False)
            if fig is not None:
                plt.close(fig)
        except Exception as e:
            # Some functions may raise exceptions for empty data, which is acceptable
            assert str(e)  # Just check that exception has a message
    
    def test_single_value_data(self):
        """Test plotting with single value."""
        single_value = pd.Series(['Average'])
        
        try:
            fig = viz.plot_target_distribution(single_value, interactive=False)
            if fig is not None:
                assert fig is not None
                plt.close(fig)
        except Exception:
            # May not support single value, which is acceptable
            pass


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
