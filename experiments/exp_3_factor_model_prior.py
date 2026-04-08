"""
Experiment 3: Impact Analysis of a Factor Model Prior in Portfolio Optimization

This experiment investigates the effect of integrating a prior estimator,
specifically a factor model with loadings estimated via ridge regression,
into a minimum-variance portfolio optimization problem.

Using skfolio library for portfolio optimization - Context7 confirmed
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge

# Using skfolio for portfolio optimization - Context7 confirmed
from skfolio.datasets import load_sp500_dataset, load_factors_dataset
from skfolio.preprocessing import prices_to_returns
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.prior import FactorModel
from skfolio import RiskMeasure


def load_and_prepare_data(
    test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load S&P 500 and factor datasets and prepare train/test splits.
    
    Parameters
    ----------
    test_size : float, default=0.2
        Proportion of data to use for testing
        
    Returns
    -------
    X_train : pd.DataFrame
        Training asset returns data
    X_test : pd.DataFrame
        Testing asset returns data
    y_train : pd.DataFrame
        Training factor returns data
    y_test : pd.DataFrame
        Testing factor returns data
    """
    # Using skfolio's load_sp500_dataset and load_factors_dataset - Context7 confirmed
    prices = load_sp500_dataset()
    factor_prices = load_factors_dataset()
    
    # Convert prices to returns using skfolio's function - Context7 confirmed
    X, y = prices_to_returns(prices, factor_prices)
    
    # Split data chronologically (no shuffle to preserve time series)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )
    
    return X_train, X_test, y_train, y_test


def create_control_optimizer(
    l2_coef: float = 0.01,
    max_weight_aapl: float = 0.2
) -> MeanRisk:
    """
    Create control optimizer without factor model prior.
    
    Parameters
    ----------
    l2_coef : float, default=0.01
        L2 regularization coefficient (λ)
    max_weight_aapl : float, default=0.2
        Maximum weight constraint for AAPL
        
    Returns
    -------
    model : MeanRisk
        Configured optimizer without prior
    """
    # Using skfolio MeanRisk optimizer - Context7 confirmed
    model = MeanRisk(
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        risk_measure=RiskMeasure.VARIANCE,
        l2_coef=l2_coef,
        max_weights={"AAPL": max_weight_aapl},
    )
    
    return model


def create_treatment_optimizer(
    l2_coef: float = 0.01,
    max_weight_aapl: float = 0.2,
    ridge_alpha: float = 0.1
) -> MeanRisk:
    """
    Create treatment optimizer with factor model prior using Ridge regression.
    
    Parameters
    ----------
    l2_coef : float, default=0.01
        L2 regularization coefficient (λ)
    max_weight_aapl : float, default=0.2
        Maximum weight constraint for AAPL
    ridge_alpha : float, default=0.1
        Ridge regression regularization strength
        
    Returns
    -------
    model : MeanRisk
        Configured optimizer with factor model prior
    """
    # Using skfolio FactorModel with Ridge regression - Context7 confirmed
    from skfolio.prior import LoadingMatrixRegression
    
    factor_model = FactorModel(
        loading_matrix_estimator=LoadingMatrixRegression(linear_regressor=Ridge(alpha=ridge_alpha))
    )
    
    model = MeanRisk(
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        risk_measure=RiskMeasure.VARIANCE,
        l2_coef=l2_coef,
        max_weights={"AAPL": max_weight_aapl},
        prior_estimator=factor_model,
    )
    
    return model


def evaluate_portfolio(
    model: MeanRisk,
    X_test: pd.DataFrame,
    annualization_factor: int = 252
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Evaluate portfolio performance on test set.
    
    Parameters
    ----------
    model : MeanRisk
        Fitted optimizer
    X_test : pd.DataFrame
        Test returns data
    annualization_factor : int, default=252
        Factor for annualizing metrics
        
    Returns
    -------
    metrics : dict
        Performance metrics
    weights : np.ndarray
        Portfolio weights
    """
    # Predict on test set
    portfolio = model.predict(X_test)
    
    metrics = {
        'annualized_mean': portfolio.annualized_mean,
        'annualized_std': portfolio.annualized_standard_deviation,
        'sharpe_ratio': portfolio.annualized_sharpe_ratio,
        'max_drawdown': portfolio.max_drawdown,
    }
    
    weights = model.weights_
    
    return metrics, weights


def plot_weight_comparison(
    control_weights: np.ndarray,
    treatment_weights: np.ndarray,
    asset_names: list,
    save_path: str = "results/exp_3_weight_comparison.png",
    top_n: int = 20
) -> None:
    """
    Plot comparison of portfolio weights between control and treatment.
    
    Parameters
    ----------
    control_weights : np.ndarray
        Weights from control optimizer
    treatment_weights : np.ndarray
        Weights from treatment optimizer
    asset_names : list
        List of asset names
    save_path : str
        Path to save the plot
    top_n : int, default=20
        Number of top assets to display
    """
    # Get top N assets by absolute weight in either portfolio
    combined_weights = np.abs(control_weights) + np.abs(treatment_weights)
    top_indices = np.argsort(combined_weights)[-top_n:][::-1]
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame({
        'Control (No Prior)': control_weights[top_indices],
        'Treatment (Factor Prior)': treatment_weights[top_indices],
    }, index=[asset_names[i] for i in top_indices])
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 10))
    comparison_df.plot(kind='barh', ax=ax, width=0.8)
    
    ax.set_xlabel('Portfolio Weight', fontsize=12)
    ax.set_ylabel('Asset', fontsize=12)
    ax.set_title(f'Portfolio Weight Comparison: Top {top_n} Assets', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    # Ensure results directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {save_path}")


def plot_performance_comparison(
    control_metrics: Dict[str, float],
    treatment_metrics: Dict[str, float],
    save_path: str = "results/exp_3_performance_comparison.png"
) -> None:
    """
    Plot performance metrics comparison.
    
    Parameters
    ----------
    control_metrics : dict
        Metrics for control optimizer
    treatment_metrics : dict
        Metrics for treatment optimizer
    save_path : str
        Path to save the plot
    """
    metrics_to_plot = ['annualized_mean', 'annualized_std', 'sharpe_ratio']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        
        values = [control_metrics[metric], treatment_metrics[metric]]
        labels = ['Control\n(No Prior)', 'Treatment\n(Factor Prior)']
        colors = ['#3498db', '#e74c3c']
        
        bars = ax.bar(labels, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Format title
        title = metric.replace('_', ' ').title()
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel('Value', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Out-of-Sample Performance Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Ensure results directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {save_path}")


def create_comparison_table(
    control_metrics: Dict[str, float],
    treatment_metrics: Dict[str, float]
) -> pd.DataFrame:
    """
    Create a comparison table of performance metrics.
    
    Parameters
    ----------
    control_metrics : dict
        Metrics for control optimizer
    treatment_metrics : dict
        Metrics for treatment optimizer
        
    Returns
    -------
    comparison_df : pd.DataFrame
        Comparison table
    """
    comparison_df = pd.DataFrame({
        'Control (No Prior)': control_metrics,
        'Treatment (Factor Prior)': treatment_metrics,
    }).T
    
    # Calculate differences
    diff = {}
    for key in control_metrics.keys():
        diff[key] = treatment_metrics[key] - control_metrics[key]
    
    comparison_df.loc['Difference'] = diff
    
    return comparison_df


def run_experiment() -> Dict[str, Any]:
    """
    Run the complete Experiment 3.
    
    Returns
    -------
    results : dict
        Dictionary containing all experiment results and metrics
    """
    print("=" * 80)
    print("EXPERIMENT 3: Impact Analysis of Factor Model Prior")
    print("=" * 80)
    
    # Step 1: Load and prepare data
    print("\n1. Loading and preparing data...")
    X_train, X_test, y_train, y_test = load_and_prepare_data(test_size=0.2)
    print(f"   Asset training set: {X_train.shape[0]} periods, {X_train.shape[1]} assets")
    print(f"   Asset test set: {X_test.shape[0]} periods, {X_test.shape[1]} assets")
    print(f"   Factor training set: {y_train.shape[0]} periods, {y_train.shape[1]} factors")
    print(f"   Factor test set: {y_test.shape[0]} periods, {y_test.shape[1]} factors")
    
    # Step 2: Create optimizers
    print("\n2. Creating optimizers...")
    control_model = create_control_optimizer(l2_coef=0.01, max_weight_aapl=0.2)
    treatment_model = create_treatment_optimizer(
        l2_coef=0.01, max_weight_aapl=0.2, ridge_alpha=0.1
    )
    print(f"   Control: MeanRisk (VARIANCE, no prior)")
    print(f"   Treatment: MeanRisk (VARIANCE, FactorModel with Ridge α=0.1)")
    
    # Step 3: Fit models
    print("\n3. Fitting models...")
    control_model.fit(X_train)
    print(f"   Control model fitted")
    
    treatment_model.fit(X_train, y_train)
    print(f"   Treatment model fitted")
    
    # Step 4: Evaluate on test set
    print("\n4. Evaluating on test set...")
    control_metrics, control_weights = evaluate_portfolio(control_model, X_test)
    treatment_metrics, treatment_weights = evaluate_portfolio(treatment_model, X_test)
    
    comparison_df = create_comparison_table(control_metrics, treatment_metrics)
    
    print("\n   Performance Comparison:")
    print(comparison_df.to_string())
    
    # Step 5: Plot results
    print("\n5. Plotting results...")
    plot_performance_comparison(control_metrics, treatment_metrics)
    plot_weight_comparison(
        control_weights, treatment_weights, 
        list(X_train.columns), top_n=20
    )
    
    # Compile results
    results = {
        'experiment': 'exp_3',
        'control_metrics': control_metrics,
        'treatment_metrics': treatment_metrics,
        'comparison_table': comparison_df,
        'control_weights': control_weights,
        'treatment_weights': treatment_weights,
    }
    
    print("\n" + "=" * 80)
    print("EXPERIMENT 3 COMPLETED")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    results = run_experiment()
