"""
Experiment 2: Walk-Forward Evaluation of Stacking Optimization vs. Equal-Weighted Benchmark

This experiment evaluates the out-of-sample performance of an ensemble portfolio
strategy (StackingOptimization) against a naive EqualWeighted benchmark using
walk-forward cross-validation.

Using skfolio library for portfolio optimization - Context7 confirmed
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split

# Using skfolio for portfolio optimization - Context7 confirmed
from skfolio.datasets import load_sp500_dataset
from skfolio.preprocessing import prices_to_returns
from skfolio.optimization import (
    MeanRisk,
    InverseVolatility,
    HierarchicalRiskParity,
    EqualWeighted,
    StackingOptimization
)
from skfolio.model_selection import WalkForward, cross_val_predict
from skfolio import RiskMeasure


def load_and_prepare_data(test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load S&P 500 dataset and prepare train/test splits.
    
    Parameters
    ----------
    test_size : float, default=0.2
        Proportion of data to use for testing
        
    Returns
    -------
    X_train : pd.DataFrame
        Training returns data (not used for walk-forward, but kept for consistency)
    X_test : pd.DataFrame
        Testing returns data (used for walk-forward evaluation)
    """
    # Using skfolio's load_sp500_dataset - Context7 confirmed
    prices = load_sp500_dataset()
    
    # Convert prices to returns using skfolio's function - Context7 confirmed
    X = prices_to_returns(prices)
    
    # Split data chronologically (no shuffle to preserve time series)
    X_train, X_test = train_test_split(X, test_size=test_size, shuffle=False)
    
    return X_train, X_test


def create_stacking_model() -> StackingOptimization:
    """
    Create StackingOptimization model with specified base and final estimators.
    
    Base estimators:
    - InverseVolatility
    - MeanRisk with CVaR risk measure
    - HierarchicalRiskParity
    
    Final estimator:
    - MeanRisk with CVaR risk measure
    
    Returns
    -------
    model : StackingOptimization
        Configured stacking model
    """
    # Using skfolio StackingOptimization - Context7 confirmed
    base_estimators = [
        ('InverseVolatility', InverseVolatility()),
        ('MeanRisk_CVaR', MeanRisk(risk_measure=RiskMeasure.CVAR)),
        ('HierarchicalRiskParity', HierarchicalRiskParity()),
    ]
    
    final_estimator = MeanRisk(risk_measure=RiskMeasure.CVAR)
    
    model = StackingOptimization(
        estimators=base_estimators,
        final_estimator=final_estimator,
    )
    
    return model


def create_benchmark_model() -> EqualWeighted:
    """
    Create EqualWeighted benchmark model.
    
    Returns
    -------
    model : EqualWeighted
        Equal-weighted portfolio model
    """
    # Using skfolio EqualWeighted - Context7 confirmed
    return EqualWeighted()


def walk_forward_evaluation(
    model: Any,
    X_test: pd.DataFrame,
    train_size: int = 252,
    test_size: int = 60
) -> Any:
    """
    Perform walk-forward cross-validation on test set.
    
    Parameters
    ----------
    model : Any
        Portfolio optimization model
    X_test : pd.DataFrame
        Test returns data
    train_size : int, default=252
        Training window size
    test_size : int, default=60
        Testing window size
        
    Returns
    -------
    predictions : MultiPeriodPortfolio or Portfolio
        Out-of-sample predictions
    """
    # Using skfolio WalkForward and cross_val_predict - Context7 confirmed
    cv = WalkForward(train_size=train_size, test_size=test_size)
    
    predictions = cross_val_predict(model, X_test, cv=cv)
    
    return predictions


def calculate_performance_metrics(
    portfolio: Any,
    annualization_factor: int = 252
) -> Dict[str, float]:
    """
    Calculate performance metrics for a portfolio.
    
    Parameters
    ----------
    portfolio : Portfolio or MultiPeriodPortfolio
        Portfolio object with performance metrics
    annualization_factor : int, default=252
        Factor for annualizing metrics
        
    Returns
    -------
    metrics : dict
        Dictionary of performance metrics
    """
    metrics = {
        'annualized_mean': portfolio.annualized_mean,
        'annualized_std': portfolio.annualized_standard_deviation,
        'sharpe_ratio': portfolio.annualized_sharpe_ratio,
        'max_drawdown': portfolio.max_drawdown,
        'mean': portfolio.mean,
        'std': portfolio.standard_deviation,
    }
    
    return metrics


def plot_cumulative_returns(
    stacking_portfolio: Any,
    benchmark_portfolio: Any,
    save_path: str = "results/exp_2_cumulative_returns.png"
) -> None:
    """
    Plot cumulative returns for stacking and benchmark portfolios.
    
    Parameters
    ----------
    stacking_portfolio : Portfolio or MultiPeriodPortfolio
        Stacking model portfolio
    benchmark_portfolio : Portfolio or MultiPeriodPortfolio
        Benchmark portfolio
    save_path : str
        Path to save the plot
    """
    plt.figure(figsize=(14, 8))
    
    # Get cumulative returns
    stacking_returns = np.asarray(stacking_portfolio)
    benchmark_returns = np.asarray(benchmark_portfolio)
    
    stacking_cumulative = (1 + stacking_returns).cumprod()
    benchmark_cumulative = (1 + benchmark_returns).cumprod()
    
    # Plot
    plt.plot(stacking_cumulative, 'b-', linewidth=2, label='Stacking Optimization', alpha=0.8)
    plt.plot(benchmark_cumulative, 'r--', linewidth=2, label='Equal Weighted', alpha=0.8)
    
    plt.xlabel('Time Period', fontsize=12)
    plt.ylabel('Cumulative Return', fontsize=12)
    plt.title('Walk-Forward Out-of-Sample Performance: Stacking vs. Equal-Weighted', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    
    # Ensure results directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {save_path}")


def create_performance_comparison_table(
    stacking_metrics: Dict[str, float],
    benchmark_metrics: Dict[str, float]
) -> pd.DataFrame:
    """
    Create a comparison table of performance metrics.
    
    Parameters
    ----------
    stacking_metrics : dict
        Metrics for stacking model
    benchmark_metrics : dict
        Metrics for benchmark model
        
    Returns
    -------
    comparison_df : pd.DataFrame
        Comparison table
    """
    comparison_df = pd.DataFrame({
        'Stacking Optimization': stacking_metrics,
        'Equal Weighted': benchmark_metrics,
    }).T
    
    return comparison_df


def run_experiment() -> Dict[str, Any]:
    """
    Run the complete Experiment 2.
    
    Returns
    -------
    results : dict
        Dictionary containing all experiment results and metrics
    """
    print("=" * 80)
    print("EXPERIMENT 2: Walk-Forward Stacking Optimization vs. Equal-Weighted")
    print("=" * 80)
    
    # Step 1: Load and prepare data
    print("\n1. Loading and preparing data...")
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    print(f"   Training set: {X_train.shape[0]} periods, {X_train.shape[1]} assets")
    print(f"   Test set: {X_test.shape[0]} periods, {X_test.shape[1]} assets")
    print(f"   Walk-forward evaluation will be performed on test set only")
    
    # Step 2: Create models
    print("\n2. Creating models...")
    stacking_model = create_stacking_model()
    benchmark_model = create_benchmark_model()
    print(f"   Stacking model: InverseVolatility + MeanRisk(CVaR) + HRP")
    print(f"   Final estimator: MeanRisk(CVaR)")
    print(f"   Benchmark: EqualWeighted")
    
    # Step 3: Walk-forward evaluation
    print("\n3. Performing walk-forward evaluation...")
    print(f"   Training window: 252 periods")
    print(f"   Testing window: 60 periods")
    
    stacking_portfolio = walk_forward_evaluation(
        stacking_model, X_test, train_size=252, test_size=60
    )
    print(f"   Stacking model evaluation complete")
    
    benchmark_portfolio = walk_forward_evaluation(
        benchmark_model, X_test, train_size=252, test_size=60
    )
    print(f"   Benchmark model evaluation complete")
    
    # Step 4: Calculate metrics
    print("\n4. Calculating performance metrics...")
    stacking_metrics = calculate_performance_metrics(stacking_portfolio)
    benchmark_metrics = calculate_performance_metrics(benchmark_portfolio)
    
    comparison_df = create_performance_comparison_table(stacking_metrics, benchmark_metrics)
    
    print("\n   Performance Comparison:")
    print(comparison_df.to_string())
    
    # Step 5: Plot results
    print("\n5. Plotting cumulative returns...")
    plot_cumulative_returns(stacking_portfolio, benchmark_portfolio)
    
    # Compile results
    results = {
        'experiment': 'exp_2',
        'stacking_metrics': stacking_metrics,
        'benchmark_metrics': benchmark_metrics,
        'comparison_table': comparison_df,
    }
    
    print("\n" + "=" * 80)
    print("EXPERIMENT 2 COMPLETED")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    results = run_experiment()
