"""
Tests for Experiment 2: Walk-Forward Stacking Optimization

These tests verify the implementation adheres to the paper's methodology.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add experiments to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'experiments'))

from exp_2_stacking_optimization import (
    load_and_prepare_data,
    create_stacking_model,
    create_benchmark_model,
    walk_forward_evaluation,
    calculate_performance_metrics,
)


def test_data_loading():
    """Test that data is loaded and split correctly."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    
    # Verify data types
    assert isinstance(X_train, pd.DataFrame), "Training data should be DataFrame"
    assert isinstance(X_test, pd.DataFrame), "Test data should be DataFrame"
    
    # Verify split ratio
    total_len = len(X_train) + len(X_test)
    train_ratio = len(X_train) / total_len
    assert 0.75 < train_ratio < 0.85, f"Train ratio should be ~0.8, got {train_ratio}"
    
    # Verify chronological split
    assert X_train.index[-1] < X_test.index[0], "Test data should come after training data"
    
    # Verify sufficient data for walk-forward (need at least train_size + test_size)
    assert len(X_test) >= 312, f"Test set should have at least 312 periods, got {len(X_test)}"
    
    print("✓ Data loading test passed")


def test_stacking_model_creation():
    """Test that stacking model is created with correct estimators."""
    model = create_stacking_model()
    
    # Verify model type
    assert model is not None, "Stacking model should be created"
    assert hasattr(model, 'estimators'), "Model should have estimators attribute"
    
    # Verify number of base estimators (should be 3)
    assert len(model.estimators) == 3, f"Should have 3 base estimators, got {len(model.estimators)}"
    
    # Verify estimator names
    estimator_names = [name for name, _ in model.estimators]
    assert 'InverseVolatility' in estimator_names, "Should include InverseVolatility"
    assert 'MeanRisk_CVaR' in estimator_names, "Should include MeanRisk with CVaR"
    assert 'HierarchicalRiskParity' in estimator_names, "Should include HRP"
    
    # Verify final estimator exists
    assert hasattr(model, 'final_estimator'), "Model should have final_estimator"
    assert model.final_estimator is not None, "Final estimator should not be None"
    
    print("✓ Stacking model creation test passed")


def test_benchmark_model_creation():
    """Test that benchmark model is created correctly."""
    model = create_benchmark_model()
    
    # Verify model type
    assert model is not None, "Benchmark model should be created"
    
    print("✓ Benchmark model creation test passed")


def test_walk_forward_evaluation():
    """Test that walk-forward evaluation works correctly."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    
    # Use benchmark model for faster testing
    model = create_benchmark_model()
    
    # Perform walk-forward evaluation
    predictions = walk_forward_evaluation(
        model, X_test, train_size=252, test_size=60
    )
    
    # Verify predictions exist
    assert predictions is not None, "Predictions should not be None"
    
    # Verify predictions can be converted to array
    pred_array = np.asarray(predictions)
    assert len(pred_array) > 0, "Predictions should have length > 0"
    
    # Verify all predictions are finite
    assert np.all(np.isfinite(pred_array)), "All predictions should be finite"
    
    # Verify predictions are returns (should be between -1 and 1 for daily returns)
    assert np.all(pred_array > -1), "Returns should be > -1"
    assert np.all(pred_array < 1), "Returns should be < 1"
    
    print("✓ Walk-forward evaluation test passed")


def test_performance_metrics_calculation():
    """Test that performance metrics are calculated correctly."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    model = create_benchmark_model()
    
    predictions = walk_forward_evaluation(
        model, X_test, train_size=252, test_size=60
    )
    
    metrics = calculate_performance_metrics(predictions, annualization_factor=252)
    
    # Verify all expected metrics are present
    expected_keys = [
        'annualized_mean', 'annualized_std', 'sharpe_ratio',
        'max_drawdown', 'mean', 'std'
    ]
    
    for key in expected_keys:
        assert key in metrics, f"Metric {key} should be present"
        assert np.isfinite(metrics[key]), f"Metric {key} should be finite"
    
    # Verify metric ranges
    assert -0.5 < metrics['annualized_mean'] < 1.0, \
        f"Annualized mean should be reasonable, got {metrics['annualized_mean']}"
    assert 0 < metrics['annualized_std'] < 0.5, \
        f"Annualized std should be positive and reasonable, got {metrics['annualized_std']}"
    assert -5 < metrics['sharpe_ratio'] < 5, \
        f"Sharpe ratio should be reasonable, got {metrics['sharpe_ratio']}"
    assert 0 <= metrics['max_drawdown'] <= 1, \
        f"Max drawdown should be between 0 and 1, got {metrics['max_drawdown']}"
    
    print("✓ Performance metrics calculation test passed")


def test_stacking_vs_benchmark():
    """Test that both stacking and benchmark models can be evaluated."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    
    # Create models
    stacking_model = create_stacking_model()
    benchmark_model = create_benchmark_model()
    
    # Evaluate both (use smaller windows for faster testing)
    stacking_predictions = walk_forward_evaluation(
        stacking_model, X_test, train_size=126, test_size=30
    )
    benchmark_predictions = walk_forward_evaluation(
        benchmark_model, X_test, train_size=126, test_size=30
    )
    
    # Calculate metrics
    stacking_metrics = calculate_performance_metrics(stacking_predictions)
    benchmark_metrics = calculate_performance_metrics(benchmark_predictions)
    
    # Verify both have valid metrics
    assert stacking_metrics['annualized_std'] > 0, "Stacking std should be positive"
    assert benchmark_metrics['annualized_std'] > 0, "Benchmark std should be positive"
    
    # Verify metrics are different (models should produce different results)
    assert stacking_metrics['annualized_mean'] != benchmark_metrics['annualized_mean'], \
        "Models should produce different results"
    
    print("✓ Stacking vs benchmark test passed")


def test_walk_forward_window_sizes():
    """Test that walk-forward works with specified window sizes."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    model = create_benchmark_model()
    
    # Test with paper's specified sizes
    predictions = walk_forward_evaluation(
        model, X_test, train_size=252, test_size=60
    )
    
    pred_array = np.asarray(predictions)
    
    # Verify we get predictions
    assert len(pred_array) > 0, "Should get predictions with specified window sizes"
    
    # The number of predictions should be related to the test set size and window sizes
    # Number of folds = (len(X_test) - train_size) // test_size
    expected_folds = (len(X_test) - 252) // 60
    
    # We should have at least some predictions
    assert expected_folds > 0, "Should have at least one fold"
    
    print("✓ Walk-forward window sizes test passed")


def test_out_of_sample_evaluation():
    """Test that evaluation is truly out-of-sample."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    
    # The key requirement: walk-forward is performed on X_test only
    # This ensures true out-of-sample evaluation
    
    model = create_benchmark_model()
    predictions = walk_forward_evaluation(
        model, X_test, train_size=252, test_size=60
    )
    
    pred_array = np.asarray(predictions)
    
    # Verify predictions exist and are from test set
    assert len(pred_array) > 0, "Should have out-of-sample predictions"
    assert len(pred_array) <= len(X_test), "Predictions should not exceed test set size"
    
    print("✓ Out-of-sample evaluation test passed")


def test_edge_cases():
    """Test edge cases and robustness."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    
    # Test with minimum viable window sizes
    model = create_benchmark_model()
    
    # Smaller windows for edge case testing
    predictions = walk_forward_evaluation(
        model, X_test, train_size=100, test_size=20
    )
    
    assert predictions is not None, "Should handle smaller window sizes"
    
    pred_array = np.asarray(predictions)
    assert len(pred_array) > 0, "Should produce predictions with smaller windows"
    
    print("✓ Edge cases test passed")


def test_annualization():
    """Test that annualization factor is applied correctly."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    model = create_benchmark_model()
    
    predictions = walk_forward_evaluation(
        model, X_test, train_size=126, test_size=30
    )
    
    metrics = calculate_performance_metrics(predictions, annualization_factor=252)
    
    # Verify annualized metrics are in reasonable ranges
    # Annualized return should be roughly 252 times daily return
    daily_mean = metrics['mean']
    annualized_mean = metrics['annualized_mean']
    
    # The relationship should be approximately: annualized = daily * 252
    # Allow for some deviation due to compounding
    assert abs(annualized_mean - daily_mean * 252) < abs(daily_mean * 252 * 0.5), \
        "Annualized mean should be approximately daily mean * 252"
    
    # Annualized std should be approximately daily std * sqrt(252)
    daily_std = metrics['std']
    annualized_std = metrics['annualized_std']
    
    assert abs(annualized_std - daily_std * np.sqrt(252)) < daily_std * np.sqrt(252) * 0.5, \
        "Annualized std should be approximately daily std * sqrt(252)"
    
    print("✓ Annualization test passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
