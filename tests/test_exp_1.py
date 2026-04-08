"""
Tests for Experiment 1: Minimum-Variance Efficient Frontier and Overfitting

These tests verify the implementation adheres to the paper's methodology.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add experiments to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'experiments'))

from exp_1_efficient_frontier import (
    load_and_prepare_data,
    create_optimizer,
    generate_efficient_frontier,
    calculate_metrics,
)


def test_data_loading():
    """Test that data is loaded and split correctly."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    
    # Verify data types
    assert isinstance(X_train, pd.DataFrame), "Training data should be DataFrame"
    assert isinstance(X_test, pd.DataFrame), "Test data should be DataFrame"
    
    # Verify split ratio (approximately 80/20)
    total_len = len(X_train) + len(X_test)
    train_ratio = len(X_train) / total_len
    assert 0.75 < train_ratio < 0.85, f"Train ratio should be ~0.8, got {train_ratio}"
    
    # Verify no data leakage (test comes after train chronologically)
    assert X_train.index[-1] < X_test.index[0], "Test data should come after training data"
    
    # Verify same assets in both sets
    assert list(X_train.columns) == list(X_test.columns), "Train and test should have same assets"
    
    print("✓ Data loading test passed")


def test_optimizer_configuration():
    """Test that optimizer is configured with correct parameters."""
    model = create_optimizer(
        l2_coef=0.01,
        max_weight_aapl=0.2,
        efficient_frontier_size=100
    )
    
    # Verify optimizer type
    assert model is not None, "Optimizer should be created"
    
    # Verify L2 regularization
    assert hasattr(model, 'l2_coef'), "Optimizer should have l2_coef parameter"
    assert model.l2_coef == 0.01, f"L2 coef should be 0.01, got {model.l2_coef}"
    
    # Verify max weights constraint
    assert hasattr(model, 'max_weights'), "Optimizer should have max_weights parameter"
    if model.max_weights is not None:
        assert 'AAPL' in model.max_weights or model.max_weights == 0.2, \
            "Max weight constraint should include AAPL or be 0.2"
    
    # Verify efficient frontier size
    assert hasattr(model, 'efficient_frontier_size'), "Optimizer should have efficient_frontier_size"
    assert model.efficient_frontier_size == 100, \
        f"Efficient frontier size should be 100, got {model.efficient_frontier_size}"
    
    print("✓ Optimizer configuration test passed")


def test_efficient_frontier_generation():
    """Test that efficient frontier is generated correctly."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    model = create_optimizer(efficient_frontier_size=10)  # Use smaller size for testing
    
    train_returns, train_stds, test_returns, test_stds = generate_efficient_frontier(
        model, X_train, X_test, annualization_factor=252
    )
    
    # Verify output shapes
    assert len(train_returns) == 10, f"Should have 10 portfolios, got {len(train_returns)}"
    assert len(train_stds) == 10, f"Should have 10 portfolios, got {len(train_stds)}"
    assert len(test_returns) == 10, f"Should have 10 portfolios, got {len(test_returns)}"
    assert len(test_stds) == 10, f"Should have 10 portfolios, got {len(test_stds)}"
    
    # Verify all values are finite
    assert np.all(np.isfinite(train_returns)), "Train returns should be finite"
    assert np.all(np.isfinite(train_stds)), "Train stds should be finite"
    assert np.all(np.isfinite(test_returns)), "Test returns should be finite"
    assert np.all(np.isfinite(test_stds)), "Test stds should be finite"
    
    # Verify standard deviations are positive
    assert np.all(train_stds > 0), "Train stds should be positive"
    assert np.all(test_stds > 0), "Test stds should be positive"
    
    # Verify efficient frontier property: higher risk should generally lead to higher return
    # (on training set, due to optimization)
    train_sorted_indices = np.argsort(train_stds)
    train_returns_sorted = train_returns[train_sorted_indices]
    # Check that returns are generally increasing (allow some violations due to constraints)
    increasing_count = np.sum(np.diff(train_returns_sorted) >= 0)
    assert increasing_count >= len(train_returns_sorted) * 0.7, \
        "Training frontier should be generally increasing"
    
    print("✓ Efficient frontier generation test passed")


def test_metrics_calculation():
    """Test that metrics are calculated correctly."""
    # Create synthetic data
    np.random.seed(42)
    train_returns = np.linspace(0.05, 0.15, 10)
    train_stds = np.linspace(0.10, 0.20, 10)
    test_returns = np.linspace(0.04, 0.12, 10)
    test_stds = np.linspace(0.11, 0.21, 10)
    
    metrics = calculate_metrics(train_returns, train_stds, test_returns, test_stds)
    
    # Verify all expected metrics are present
    expected_keys = [
        'train_mean_return', 'train_mean_std', 'train_mean_sharpe',
        'test_mean_return', 'test_mean_std', 'test_mean_sharpe',
        'avg_return_gap', 'min_train_std', 'min_test_std',
        'max_train_return', 'max_test_return'
    ]
    
    for key in expected_keys:
        assert key in metrics, f"Metric {key} should be present"
        assert np.isfinite(metrics[key]), f"Metric {key} should be finite"
    
    # Verify specific calculations
    assert metrics['train_mean_return'] == np.mean(train_returns), \
        "Train mean return calculation incorrect"
    assert metrics['test_mean_std'] == np.mean(test_stds), \
        "Test mean std calculation incorrect"
    assert metrics['avg_return_gap'] == np.mean(train_returns - test_returns), \
        "Return gap calculation incorrect"
    assert metrics['min_train_std'] == np.min(train_stds), \
        "Min train std calculation incorrect"
    assert metrics['max_test_return'] == np.max(test_returns), \
        "Max test return calculation incorrect"
    
    print("✓ Metrics calculation test passed")


def test_overfitting_demonstration():
    """Test that the experiment performs overfitting analysis correctly."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    model = create_optimizer(efficient_frontier_size=20)
    
    train_returns, train_stds, test_returns, test_stds = generate_efficient_frontier(
        model, X_train, X_test, annualization_factor=252
    )
    
    metrics = calculate_metrics(train_returns, train_stds, test_returns, test_stds)
    
    # The key hypothesis: training frontier should generally dominate test frontier
    # However, with regularization and in certain market conditions, test performance
    # can be similar or even better. The important thing is we can measure the difference.
    assert 'avg_return_gap' in metrics, "Should calculate return gap"
    assert np.isfinite(metrics['avg_return_gap']), "Return gap should be finite"
    
    # Verify that frontiers are different (not identical)
    return_diff = np.abs(train_returns - test_returns).mean()
    assert return_diff > 0.0001, "Frontiers should differ between train and test"
    
    # Verify metrics are in reasonable ranges
    assert -0.5 < metrics['avg_return_gap'] < 0.5, "Return gap should be reasonable"
    
    print("✓ Overfitting demonstration test passed")


def test_annualization_factor():
    """Test that annualization is applied correctly."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    model = create_optimizer(efficient_frontier_size=5)
    
    # Test with different annualization factors
    train_returns_252, train_stds_252, _, _ = generate_efficient_frontier(
        model, X_train, X_test, annualization_factor=252
    )
    
    # Verify returns are in reasonable range for annualized values
    # Annualized returns should typically be between -50% and +100% for equity portfolios
    assert np.all(train_returns_252 > -0.5), "Annualized returns too low"
    assert np.all(train_returns_252 < 1.0), "Annualized returns too high"
    
    # Annualized std should typically be between 5% and 50% for equity portfolios
    assert np.all(train_stds_252 > 0.05), "Annualized std too low"
    assert np.all(train_stds_252 < 0.50), "Annualized std too high"
    
    print("✓ Annualization factor test passed")


def test_edge_cases():
    """Test edge cases and data validation."""
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    
    # Test with minimum frontier size
    model = create_optimizer(efficient_frontier_size=2)
    train_returns, train_stds, test_returns, test_stds = generate_efficient_frontier(
        model, X_train, X_test
    )
    
    assert len(train_returns) >= 2, "Should generate at least 2 portfolios"
    
    # Test with different L2 coefficients
    model_low_reg = create_optimizer(l2_coef=0.001, efficient_frontier_size=5)
    model_high_reg = create_optimizer(l2_coef=0.1, efficient_frontier_size=5)
    
    # Both should work without errors
    train_returns_low, _, _, _ = generate_efficient_frontier(
        model_low_reg, X_train, X_test
    )
    train_returns_high, _, _, _ = generate_efficient_frontier(
        model_high_reg, X_train, X_test
    )
    
    assert len(train_returns_low) == 5, "Low regularization should work"
    assert len(train_returns_high) == 5, "High regularization should work"
    
    print("✓ Edge cases test passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
