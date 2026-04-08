"""
Tests for Experiment 3: Impact Analysis of Factor Model Prior

These tests verify the implementation adheres to the paper's methodology.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add experiments to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'experiments'))

from exp_3_factor_model_prior import (
    load_and_prepare_data,
    create_control_optimizer,
    create_treatment_optimizer,
    evaluate_portfolio,
)


def test_data_loading():
    """Test that asset and factor data are loaded and aligned correctly."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    # Verify data types
    assert isinstance(X_train, pd.DataFrame), "Asset training data should be DataFrame"
    assert isinstance(X_test, pd.DataFrame), "Asset test data should be DataFrame"
    assert isinstance(y_train, pd.DataFrame), "Factor training data should be DataFrame"
    assert isinstance(y_test, pd.DataFrame), "Factor test data should be DataFrame"
    
    # Verify split ratio
    total_len = len(X_train) + len(X_test)
    train_ratio = len(X_train) / total_len
    assert 0.75 < train_ratio < 0.85, f"Train ratio should be ~0.8, got {train_ratio}"
    
    # Verify chronological split
    assert X_train.index[-1] < X_test.index[0], "Test data should come after training data"
    assert y_train.index[-1] < y_test.index[0], "Factor test should come after training"
    
    # Verify temporal alignment between assets and factors
    assert len(X_train) == len(y_train), "Asset and factor training sets should be aligned"
    assert len(X_test) == len(y_test), "Asset and factor test sets should be aligned"
    
    # Verify indices match
    assert (X_train.index == y_train.index).all(), "Training indices should match"
    assert (X_test.index == y_test.index).all(), "Test indices should match"
    
    print("✓ Data loading test passed")


def test_control_optimizer_creation():
    """Test that control optimizer is created without prior."""
    model = create_control_optimizer(l2_coef=0.01, max_weight_aapl=0.2)
    
    # Verify model exists
    assert model is not None, "Control optimizer should be created"
    
    # Verify L2 regularization
    assert hasattr(model, 'l2_coef'), "Optimizer should have l2_coef"
    assert model.l2_coef == 0.01, f"L2 coef should be 0.01, got {model.l2_coef}"
    
    # Verify max weights constraint
    assert hasattr(model, 'max_weights'), "Optimizer should have max_weights"
    
    # Verify no prior estimator (or it's None)
    if hasattr(model, 'prior_estimator'):
        assert model.prior_estimator is None, "Control should not have prior estimator"
    
    print("✓ Control optimizer creation test passed")


def test_treatment_optimizer_creation():
    """Test that treatment optimizer is created with factor model prior."""
    model = create_treatment_optimizer(
        l2_coef=0.01, max_weight_aapl=0.2, ridge_alpha=0.1
    )
    
    # Verify model exists
    assert model is not None, "Treatment optimizer should be created"
    
    # Verify L2 regularization
    assert hasattr(model, 'l2_coef'), "Optimizer should have l2_coef"
    assert model.l2_coef == 0.01, f"L2 coef should be 0.01, got {model.l2_coef}"
    
    # Verify prior estimator exists
    assert hasattr(model, 'prior_estimator'), "Treatment should have prior_estimator"
    assert model.prior_estimator is not None, "Prior estimator should not be None"
    
    # Verify prior estimator has loadings estimator (Ridge)
    if hasattr(model.prior_estimator, 'loadings_estimator'):
        loadings_est = model.prior_estimator.loadings_estimator
        assert loadings_est is not None, "Should have loadings estimator"
        # Check if it's Ridge with correct alpha
        if hasattr(loadings_est, 'alpha'):
            assert loadings_est.alpha == 0.1, f"Ridge alpha should be 0.1, got {loadings_est.alpha}"
    
    print("✓ Treatment optimizer creation test passed")


def test_control_model_fitting_and_evaluation():
    """Test that control model can be fitted and evaluated."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    model = create_control_optimizer(l2_coef=0.01, max_weight_aapl=0.2)
    
    # Fit model (control doesn't use factors)
    model.fit(X_train)
    
    # Verify model is fitted
    assert hasattr(model, 'weights_'), "Model should have weights after fitting"
    assert model.weights_ is not None, "Weights should not be None"
    
    # Evaluate on test set
    metrics, weights = evaluate_portfolio(model, X_test)
    
    # Verify metrics
    assert 'annualized_mean' in metrics, "Should have annualized_mean"
    assert 'annualized_std' in metrics, "Should have annualized_std"
    assert 'sharpe_ratio' in metrics, "Should have sharpe_ratio"
    assert 'max_drawdown' in metrics, "Should have max_drawdown"
    
    # Verify all metrics are finite
    for key, value in metrics.items():
        assert np.isfinite(value), f"Metric {key} should be finite"
    
    # Verify weights
    assert len(weights) > 0, "Should have portfolio weights"
    assert np.isfinite(weights).all(), "All weights should be finite"
    assert abs(np.sum(weights) - 1.0) < 0.01, "Weights should sum to approximately 1"
    
    print("✓ Control model fitting and evaluation test passed")


def test_treatment_model_fitting_and_evaluation():
    """Test that treatment model can be fitted with factors and evaluated."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    model = create_treatment_optimizer(
        l2_coef=0.01, max_weight_aapl=0.2, ridge_alpha=0.1
    )
    
    # Fit model with factors
    model.fit(X_train, y_train)
    
    # Verify model is fitted
    assert hasattr(model, 'weights_'), "Model should have weights after fitting"
    assert model.weights_ is not None, "Weights should not be None"
    
    # Evaluate on test set
    metrics, weights = evaluate_portfolio(model, X_test)
    
    # Verify metrics
    assert 'annualized_mean' in metrics, "Should have annualized_mean"
    assert 'annualized_std' in metrics, "Should have annualized_std"
    assert 'sharpe_ratio' in metrics, "Should have sharpe_ratio"
    assert 'max_drawdown' in metrics, "Should have max_drawdown"
    
    # Verify all metrics are finite
    for key, value in metrics.items():
        assert np.isfinite(value), f"Metric {key} should be finite"
    
    # Verify weights
    assert len(weights) > 0, "Should have portfolio weights"
    assert np.isfinite(weights).all(), "All weights should be finite"
    assert abs(np.sum(weights) - 1.0) < 0.01, "Weights should sum to approximately 1"
    
    print("✓ Treatment model fitting and evaluation test passed")


def test_control_vs_treatment_comparison():
    """Test that control and treatment models produce different results."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    # Create and fit both models
    control_model = create_control_optimizer(l2_coef=0.01, max_weight_aapl=0.2)
    treatment_model = create_treatment_optimizer(
        l2_coef=0.01, max_weight_aapl=0.2, ridge_alpha=0.1
    )
    
    control_model.fit(X_train)
    treatment_model.fit(X_train, y_train)
    
    # Evaluate both
    control_metrics, control_weights = evaluate_portfolio(control_model, X_test)
    treatment_metrics, treatment_weights = evaluate_portfolio(treatment_model, X_test)
    
    # Verify both produce valid results
    assert control_metrics['annualized_std'] > 0, "Control std should be positive"
    assert treatment_metrics['annualized_std'] > 0, "Treatment std should be positive"
    
    # Verify weights are different (factor prior should change allocation)
    weight_diff = np.abs(control_weights - treatment_weights).sum()
    assert weight_diff > 0.01, "Control and treatment weights should differ"
    
    # Verify metrics are different
    assert control_metrics['annualized_mean'] != treatment_metrics['annualized_mean'], \
        "Models should produce different returns"
    
    print("✓ Control vs treatment comparison test passed")


def test_max_weight_constraint():
    """Test that maximum weight constraint is respected."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    # Test control model
    control_model = create_control_optimizer(l2_coef=0.01, max_weight_aapl=0.2)
    control_model.fit(X_train)
    
    # Check AAPL weight if it exists in the dataset
    if 'AAPL' in X_train.columns:
        aapl_idx = list(X_train.columns).index('AAPL')
        aapl_weight = control_model.weights_[aapl_idx]
        assert aapl_weight <= 0.2 + 1e-6, \
            f"AAPL weight should be <= 0.2, got {aapl_weight}"
    
    # Test treatment model
    treatment_model = create_treatment_optimizer(
        l2_coef=0.01, max_weight_aapl=0.2, ridge_alpha=0.1
    )
    treatment_model.fit(X_train, y_train)
    
    if 'AAPL' in X_train.columns:
        aapl_idx = list(X_train.columns).index('AAPL')
        aapl_weight = treatment_model.weights_[aapl_idx]
        assert aapl_weight <= 0.2 + 1e-6, \
            f"AAPL weight should be <= 0.2, got {aapl_weight}"
    
    print("✓ Max weight constraint test passed")


def test_factor_model_impact():
    """Test that factor model prior has measurable impact on portfolio."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    # Create models with same parameters except prior
    control_model = create_control_optimizer(l2_coef=0.01, max_weight_aapl=0.2)
    treatment_model = create_treatment_optimizer(
        l2_coef=0.01, max_weight_aapl=0.2, ridge_alpha=0.1
    )
    
    control_model.fit(X_train)
    treatment_model.fit(X_train, y_train)
    
    control_metrics, control_weights = evaluate_portfolio(control_model, X_test)
    treatment_metrics, treatment_weights = evaluate_portfolio(treatment_model, X_test)
    
    # The hypothesis: factor prior should improve covariance estimation
    # This may lead to lower out-of-sample volatility or better risk-adjusted returns
    
    # At minimum, verify both models produce valid, different results
    assert control_metrics['annualized_std'] > 0, "Control should have positive volatility"
    assert treatment_metrics['annualized_std'] > 0, "Treatment should have positive volatility"
    
    # Verify the factor model has an impact (weights differ)
    weight_correlation = np.corrcoef(control_weights, treatment_weights)[0, 1]
    assert weight_correlation < 0.99, "Factor prior should change weight allocation"
    
    print("✓ Factor model impact test passed")


def test_ridge_alpha_parameter():
    """Test that Ridge alpha parameter is configurable."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    # Test with different alpha values
    model_low_alpha = create_treatment_optimizer(
        l2_coef=0.01, max_weight_aapl=0.2, ridge_alpha=0.01
    )
    model_high_alpha = create_treatment_optimizer(
        l2_coef=0.01, max_weight_aapl=0.2, ridge_alpha=1.0
    )
    
    # Both should fit without errors
    model_low_alpha.fit(X_train, y_train)
    model_high_alpha.fit(X_train, y_train)
    
    # Both should produce valid weights
    assert model_low_alpha.weights_ is not None, "Low alpha model should have weights"
    assert model_high_alpha.weights_ is not None, "High alpha model should have weights"
    
    # Weights should differ due to different regularization
    weight_diff = np.abs(model_low_alpha.weights_ - model_high_alpha.weights_).sum()
    assert weight_diff > 0.001, "Different alpha values should produce different weights"
    
    print("✓ Ridge alpha parameter test passed")


def test_edge_cases():
    """Test edge cases and robustness."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    # Test with extreme L2 regularization
    model_extreme_reg = create_control_optimizer(l2_coef=1.0, max_weight_aapl=0.2)
    model_extreme_reg.fit(X_train)
    
    assert model_extreme_reg.weights_ is not None, "Should handle extreme regularization"
    
    # Test with very small max weight
    model_small_weight = create_control_optimizer(l2_coef=0.01, max_weight_aapl=0.05)
    model_small_weight.fit(X_train)
    
    if 'AAPL' in X_train.columns:
        aapl_idx = list(X_train.columns).index('AAPL')
        aapl_weight = model_small_weight.weights_[aapl_idx]
        assert aapl_weight <= 0.05 + 1e-6, "Should respect small max weight"
    
    print("✓ Edge cases test passed")


def test_annualization():
    """Test that annualization is applied correctly."""
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    
    model = create_control_optimizer(l2_coef=0.01, max_weight_aapl=0.2)
    model.fit(X_train)
    
    metrics, _ = evaluate_portfolio(model, X_test, annualization_factor=252)
    
    # Verify annualized metrics are in reasonable ranges
    assert -0.5 < metrics['annualized_mean'] < 1.0, \
        f"Annualized mean should be reasonable, got {metrics['annualized_mean']}"
    assert 0.05 < metrics['annualized_std'] < 0.5, \
        f"Annualized std should be reasonable, got {metrics['annualized_std']}"
    
    print("✓ Annualization test passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
