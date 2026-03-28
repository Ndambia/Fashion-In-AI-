"""
ML Insights Extraction Module

This module provides functions to extract actionable insights from ML models and data
for the fashion marketing dashboard.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def extract_customer_segments(df: pd.DataFrame, segment_col: str = 'Purchase_History') -> Dict:
    """
    Extract customer segment statistics.
    
    Args:
        df: DataFrame with customer data
        segment_col: Column name for segments
        
    Returns:
        Dictionary with segment statistics
    """
    segments = {}
    
    for segment in df[segment_col].unique():
        segment_data = df[df[segment_col] == segment]
        
        segments[segment] = {
            'count': len(segment_data),
            'percentage': len(segment_data) / len(df) * 100,
            'avg_age': segment_data['User_Age'].mean() if 'User_Age' in df.columns else 0,
            'avg_clicks': segment_data['User_Clicks'].mean() if 'User_Clicks' in df.columns else 0,
            'avg_session_time': segment_data['User_Session_Time_s'].mean() if 'User_Session_Time_s' in df.columns else 0,
            'avg_impressions': segment_data['Impressions'].mean() if 'Impressions' in df.columns else 0,
            'conversion_rate': segment_data['Purchase_Flag'].mean() * 100 if 'Purchase_Flag' in df.columns else 0
        }
    
    return segments


def analyze_engagement_by_segment(df: pd.DataFrame, segment_col: str = 'Purchase_History') -> pd.DataFrame:
    """
    Analyze engagement metrics by customer segment.
    
    Args:
        df: DataFrame with engagement data
        segment_col: Segment column name
        
    Returns:
        DataFrame with aggregated metrics
    """
    engagement_metrics = ['User_Clicks', 'User_Session_Time_s', 'Impressions', 'Purchase_Probability']
    available_metrics = [m for m in engagement_metrics if m in df.columns]
    
    if not available_metrics:
        return pd.DataFrame()
    
    agg_dict = {metric: 'mean' for metric in available_metrics}
    if 'Purchase_Flag' in df.columns:
        agg_dict['Purchase_Flag'] = 'sum'
    
    engagement = df.groupby(segment_col).agg(agg_dict).round(2)
    engagement['count'] = df.groupby(segment_col).size()
    
    return engagement


def analyze_ad_effectiveness(
    df: pd.DataFrame,
    content_col: str,
    segment_col: str = 'Purchase_History',
    target_col: str = 'Purchase_Flag'
) -> pd.DataFrame:
    """
    Analyze ad content effectiveness by customer segment.
    
    Args:
        df: DataFrame with ad data
        content_col: Content attribute column
        segment_col: Segment column
        target_col: Target variable (purchase flag)
        
    Returns:
        Pivot table of conversion rates
    """
    if content_col not in df.columns or target_col not in df.columns:
        return pd.DataFrame()
    
    effectiveness = df.groupby([content_col, segment_col])[target_col].agg(['mean', 'count'])
    effectiveness.columns = ['conversion_rate', 'sample_size']
    effectiveness['conversion_rate'] = (effectiveness['conversion_rate'] * 100).round(2)
    
    return effectiveness.reset_index()


def get_top_features_by_importance(
    feature_names: List[str],
    importances: np.ndarray,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Get top N most important features.
    
    Args:
        feature_names: List of feature names
        importances: Feature importance values
        top_n: Number of top features to return
        
    Returns:
        DataFrame with top features
    """
    feat_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(top_n)
    
    return feat_imp


def analyze_demographics(df: pd.DataFrame) -> Dict:
    """
    Analyze customer demographics.
    
    Args:
        df: DataFrame with customer data
        
    Returns:
        Dictionary with demographic insights
    """
    insights = {}
    
    # Age analysis
    if 'User_Age' in df.columns:
        insights['age'] = {
            'mean': df['User_Age'].mean(),
            'median': df['User_Age'].median(),
            'min': df['User_Age'].min(),
            'max': df['User_Age'].max(),
            'std': df['User_Age'].std()
        }
    
    # Gender distribution
    if 'User_Gender' in df.columns:
        insights['gender'] = df['User_Gender'].value_counts().to_dict()
    
    # Segment distribution
    if 'Purchase_History' in df.columns:
        insights['segments'] = df['Purchase_History'].value_counts().to_dict()
    
    return insights


def calculate_conversion_funnel(df: pd.DataFrame) -> Dict:
    """
    Calculate conversion funnel metrics.
    
    Args:
        df: DataFrame with journey data
        
    Returns:
        Dictionary with funnel metrics
    """
    funnel = {}
    
    if 'Impressions' in df.columns:
        funnel['impressions'] = df['Impressions'].sum()
    
    if 'User_Clicks' in df.columns:
        funnel['clicks'] = df['User_Clicks'].sum()
        if 'impressions' in funnel:
            funnel['ctr'] = (funnel['clicks'] / funnel['impressions'] * 100) if funnel['impressions'] > 0 else 0
    
    if 'Purchase_Flag' in df.columns:
        funnel['purchases'] = df['Purchase_Flag'].sum()
        if 'clicks' in funnel:
            funnel['conversion_rate'] = (funnel['purchases'] / funnel['clicks'] * 100) if funnel['clicks'] > 0 else 0
    
    return funnel


def identify_high_value_segments(df: pd.DataFrame, threshold: float = 0.5) -> List[str]:
    """
    Identify high-value customer segments based on conversion rate.
    
    Args:
        df: DataFrame with customer data
        threshold: Minimum conversion rate (0-1) to be considered high-value
        
    Returns:
        List of high-value segment names
    """
    if 'Purchase_History' not in df.columns or 'Purchase_Flag' not in df.columns:
        return []
    
    segment_conversion = df.groupby('Purchase_History')['Purchase_Flag'].mean()
    high_value = segment_conversion[segment_conversion >= threshold].index.tolist()
    
    return high_value


def analyze_content_preferences(
    df: pd.DataFrame,
    content_cols: List[str] = ['Style_Attributes', 'Color', 'Season'],
    target_col: str = 'Purchase_Flag'
) -> Dict:
    """
    Analyze content preferences based on conversion rates.
    
    Args:
        df: DataFrame with content and conversion data
        content_cols: List of content attribute columns
        target_col: Target variable
        
    Returns:
        Dictionary with top performing content for each attribute
    """
    preferences = {}
    
    for col in content_cols:
        if col in df.columns:
            content_performance = df.groupby(col)[target_col].agg(['mean', 'count'])
            content_performance = content_performance[content_performance['count'] >= 10]  # Filter small samples
            content_performance = content_performance.sort_values('mean', ascending=False)
            
            preferences[col] = {
                'top_performer': content_performance.index[0] if len(content_performance) > 0 else None,
                'top_conversion_rate': content_performance['mean'].iloc[0] * 100 if len(content_performance) > 0 else 0,
                'all_performance': content_performance['mean'].to_dict()
            }
    
    return preferences


def calculate_model_metrics(y_true, y_pred) -> Dict:
    """
    Calculate comprehensive model performance metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary with metrics
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision_macro': precision_score(y_true, y_pred, average='macro'),
        'recall_macro': recall_score(y_true, y_pred, average='macro')
    }


def generate_segment_insights(segments_dict: Dict) -> List[str]:
    """
    Generate human-readable insights from segment statistics.
    
    Args:
        segments_dict: Dictionary from extract_customer_segments()
        
    Returns:
        List of insight strings
    """
    insights = []
    
    # Find largest segment
    largest_seg = max(segments_dict.items(), key=lambda x: x[1]['count'])
    insights.append(f"{largest_seg[0]} is the largest segment ({largest_seg[1]['percentage']:.1f}% of customers)")
    
    # Find highest converting segment
    highest_conv = max(segments_dict.items(), key=lambda x: x[1]['conversion_rate'])
    insights.append(f"{highest_conv[0]} has the highest conversion rate ({highest_conv[1]['conversion_rate']:.1f}%)")
    
    # Find most engaged segment (by clicks)
    most_engaged = max(segments_dict.items(), key=lambda x: x[1]['avg_clicks'])
    insights.append(f"{most_engaged[0]} customers are most engaged with avg {most_engaged[1]['avg_clicks']:.1f} clicks")
    
    # Age insights
    ages = {k: v['avg_age'] for k, v in segments_dict.items()}
    youngest = min(ages.items(), key=lambda x: x[1])
    oldest = max(ages.items(), key=lambda x: x[1])
    insights.append(f"{youngest[0]} customers are youngest (avg {youngest[1]:.0f} years), {oldest[0]} are oldest (avg {oldest[1]:.0f} years)")
    
    return insights


def calculate_roi_potential(df: pd.DataFrame, ad_cost_per_impression: float = 0.01) -> Dict:
    """
    Calculate ROI potential metrics.
    
    Args:
        df: DataFrame with campaign data
        ad_cost_per_impression: Cost per ad impression
        
    Returns:
        Dictionary with ROI metrics
    """
    roi = {}
    
    if 'Impressions' in df.columns:
        total_impressions = df['Impressions'].sum()
        roi['total_ad_cost'] = total_impressions * ad_cost_per_impression
        roi['total_impressions'] = total_impressions
    
    if 'Purchase_Flag' in df.columns and 'Price' in df.columns:
        total_revenue = df[df['Purchase_Flag'] == 1]['Price'].sum()
        roi['total_revenue'] = total_revenue
        
        if 'total_ad_cost' in roi:
            roi['roi'] = ((total_revenue - roi['total_ad_cost']) / roi['total_ad_cost'] * 100) if roi['total_ad_cost'] > 0 else 0
            roi['roas'] = (total_revenue / roi['total_ad_cost']) if roi['total_ad_cost'] > 0 else 0  # Return on Ad Spend
    
    return roi


if __name__ == '__main__':
    # Test with sample data
    print("ML Insights module loaded successfully!")
    print("Available functions:")
    print("  - extract_customer_segments")
    print("  - analyze_engagement_by_segment")
    print("  - analyze_ad_effectiveness")
    print("  - analyze_demographics")
    print("  - calculate_conversion_funnel")
    print("  - identify_high_value_segments")
    print("  - analyze_content_preferences")
    print("  - generate_segment_insights")
    print("  - calculate_roi_potential")
