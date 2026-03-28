"""
Unit Tests for ML Insights Module

Tests the ml_insights.py functions for extracting insights.
"""

import pytest
import pandas as pd
import numpy as np
from utils.ml_insights import (
    extract_customer_segments,
    analyze_engagement_by_segment,
    calculate_conversion_funnel,
    identify_high_value_segments,
    generate_segment_insights,
    calculate_roi_potential
)


class TestCustomerSegmentation:
    """Test customer segmentation functions."""
    
    def test_extract_customer_segments(self, sample_data):
        """Test customer segment extraction."""
        segments = extract_customer_segments(sample_data)
        
        assert isinstance(segments, dict)
        assert len(segments) > 0
        
        # Check each segment has expected keys
        for segment_name, stats in segments.items():
            assert 'count' in stats
            assert 'percentage' in stats
            assert 'avg_age' in stats
            assert 'conversion_rate' in stats
            assert stats['count'] > 0
            assert 0 <= stats['percentage'] <= 100
    
    def test_segment_percentages_sum(self, sample_data):
        """Test that segment percentages sum to 100."""
        segments = extract_customer_segments(sample_data)
        total_pct = sum(s['percentage'] for s in segments.values())
        assert abs(total_pct - 100.0) < 0.1  # Allow small floating point error


class TestEngagementAnalysis:
    """Test engagement analysis functions."""
    
    def test_analyze_engagement_by_segment(self, sample_data):
        """Test engagement analysis by segment."""
        engagement = analyze_engagement_by_segment(sample_data)
        
        assert isinstance(engagement, pd.DataFrame)
        assert not engagement.empty
        assert 'count' in engagement.columns
    
    def test_calculate_conversion_funnel(self, sample_data):
        """Test conversion funnel calculation."""
        funnel = calculate_conversion_funnel(sample_data)
        
        assert isinstance(funnel, dict)
        assert 'impressions' in funnel
        assert 'clicks' in funnel
        assert 'purchases' in funnel
        
        # Funnel should narrow at each stage
        if all(k in funnel for k in ['impressions', 'clicks', 'purchases']):
            assert funnel['impressions'] >= funnel['clicks']
            assert funnel['clicks'] >= funnel['purchases']


class TestSegmentIdentification:
    """Test high-value segment identification."""
    
    def test_identify_high_value_segments(self, sample_data):
        """Test high-value segment identification."""
        high_value = identify_high_value_segments(sample_data, threshold=0.4)
        
        assert isinstance(high_value, list)
        # All identified segments should be valid
        valid_segments = sample_data['Purchase_History'].unique()
        for segment in high_value:
            assert segment in valid_segments
    
    def test_high_value_threshold(self, sample_data):
        """Test that threshold affects results."""
        high_threshold_segments = identify_high_value_segments(sample_data, threshold=0.9)
        low_threshold_segments = identify_high_value_segments(sample_data, threshold=0.1)
        
        # Lower threshold should identify more or equal segments
        assert len(low_threshold_segments) >= len(high_threshold_segments)


class TestInsightGeneration:
    """Test insight generation functions."""
    
    def test_generate_segment_insights(self, sample_data):
        """Test segment insight generation."""
        segments = extract_customer_segments(sample_data)
        insights = generate_segment_insights(segments)
        
        assert isinstance(insights, list)
        assert len(insights) > 0
        
        # Each insight should be a non-empty string
        for insight in insights:
            assert isinstance(insight, str)
            assert len(insight) > 0


class TestROICalculations:
    """Test ROI calculation functions."""
    
    def test_calculate_roi_potential(self, sample_data):
        """Test ROI potential calculation."""
        roi = calculate_roi_potential(sample_data, ad_cost_per_impression=0.01)
        
        assert isinstance(roi, dict)
        if 'total_ad_cost' in roi and 'total_revenue' in roi:
            assert roi['total_ad_cost'] >= 0
            assert roi['total_revenue'] >= 0
            
            if 'roi' in roi:
                # ROI can be negative or positive
                assert isinstance(roi['roi'], (int, float))


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_dataframe(self):
        """Test functions with empty dataframe."""
        empty_df = pd.DataFrame()
        
        segments = extract_customer_segments(empty_df)
        assert len(segments) == 0
    
    def test_single_row_dataframe(self):
        """Test with single row dataframe."""
        single_row = pd.DataFrame({
            'Purchase_History': ['Average'],
            'Purchase_Flag': [1],
            'User_Age': [30],
            'User_Clicks': [5],
            'User_Session_Time_s': [120],
            'Impressions': [10]
        })
        
        segments = extract_customer_segments(single_row)
        assert len(segments) == 1
        assert segments['Average']['count'] == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
