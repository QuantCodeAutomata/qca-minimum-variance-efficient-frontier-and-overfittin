"""
Experiment 1: Minimum-Variance Efficient Frontier and Overfitting Demonstration

This experiment reproduces a constrained minimum-variance portfolio optimization
to empirically demonstrate overfitting by comparing efficient frontiers on
training vs. test datasets.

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
from skfolio.optimization import MeanRisk, ObjectiveFunction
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
        Training returns data
    X_test : pd.DataFrame
        Testing returns data
    """
    # Using skfolio's load_sp500_dataset - Context7 confirmed
    prices = load_sp500_dataset()
    
    # Convert prices to returns using skfolio's function - Context7 confirmed
    X = prices_to_returns(prices)
    
    # Split data chronologically (no shuffle to preserve time series)
    X_train, X_test = train_test_split(X, test_size=test_size, shuffle=False)
    
    return X_train, X_test


def create_optimizer(
    l2_coef: float = 0.01,
    max_weight_aapl: float = 0.2,
    efficient_frontier_size: int = 100
) -> MeanRisk:
    """
    Create and configure a MeanRisk optimizer with specified constraints.
    
    Parameters
    ----------
    l2_coef : float, default=0.01
        L2 regularization coefficient (λ)
    max_weight_aapl : float, default=0.2
        Maximum weight constraint for AAPL
    efficient_frontier_size : int, default=100
        Number of points on the efficient frontier
        
    Returns
    -------
    model : MeanRisk
        Configured optimizer
    """
    # Using skfolio MeanRisk optimizer - Context7 confirmed
    model = MeanRisk(
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        risk_measure=RiskMeasure.VARIANCE,
        l2_coef=l2_coef,
        max_weights={"AAPL": max_weight_aapl},
        efficient_frontier_size=efficient_frontier_size,
    )
    
    return model


def generate_efficient_frontier(
    model: MeanRisk,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    annualization_factor: int = 252
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate efficient frontier and evaluate on both train and test sets.
    
    Parameters
    ----------
    model : MeanRisk
        Configured optimizer
    X_train : pd.DataFrame
        Training returns data
    X_test : pd.DataFrame
        Testing returns data
    annualization_factor : int, default=252
        Factor for annualizing returns and volatility
        
    Returns
    -------
    train_returns : np.ndarray
        Annualized returns on training set
    train_stds : np.ndarray
        Annualized standard deviations on training set
    test_returns : np.ndarray
        Annualized returns on test set
    test_stds : np.ndarray
        Annualized standard deviations on test set
    """
    # Fit the model on training data
    model.fit(X_train)
    
    # Generate efficient frontier portfolios
    # Using skfolio's predict method to get frontier portfolios - Context7 confirmed
    train_population = model.predict(X_train)
    test_population = model.predict(X_test)
    
    # Extract annualized metrics
    train_returns = np.array([p.annualized_mean for p in train_population])
    train_stds = np.array([p.annualized_standard_deviation for p in train_population])
    test_returns = np.array([p.annualized_mean for p in test_population])
    test_stds = np.array([p.annualized_standard_deviation for p in test_population])
    
    return train_returns, train_stds, test_returns, test_stds


def plot_efficient_frontiers(
    train_returns: np.ndarray,
    train_stds: np.ndarray,
    test_returns: np.ndarray,
    test_stds: np.ndarray,
    save_path: str = "results/exp_1_efficient_frontier.png"
) -> None:
    """
    Plot training and test efficient frontiers.
    
    Parameters
    ----------
    train_returns : np.ndarray
        Annualized returns on training set
    train_stds : np.ndarray
        Annualized standard deviations on training set
    test_returns : np.ndarray
        Annualized returns on test set
    test_stds : np.ndarray
        Annualized standard deviations on test set
    save_path : str
        Path to save the plot
    """
    plt.figure(figsize=(12, 8))
    
    # Plot training frontier
    plt.plot(
        train_stds * 100,
        train_returns * 100,
        'b-',
        linewidth=2,
        label='Training Frontier',
        marker='o',
        markersize=3,
        alpha=0.7
    )
    
    # Plot test frontier
    plt.plot(
        test_stds * 100,
        test_returns * 100,
        'r--',
        linewidth=2,
        label='Test Frontier',
        marker='s',
        markersize=3,
        alpha=0.7
    )
    
    plt.xlabel('Annualized Standard Deviation (%)', fontsize=12)
    plt.ylabel('Annualized Mean Return (%)', fontsize=12)
    plt.title('Efficient Frontier: Training vs. Test (Overfitting Demonstration)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    
    # Ensure results directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {save_path}")


def calculate_metrics(
    train_returns: np.ndarray,
    train_stds: np.ndarray,
    test_returns: np.ndarray,
    test_stds: np.ndarray
) -> Dict[str, Any]:
    """
    Calculate summary metrics for the efficient frontiers.
    
    Parameters
    ----------
    train_returns : np.ndarray
        Annualized returns on training set
    train_stds : np.ndarray
        Annualized standard deviations on training set
    test_returns : np.ndarray
        Annualized returns on test set
    test_stds : np.ndarray
        Annualized standard deviations on test set
        
    Returns
    -------
    metrics : dict
        Dictionary containing summary metrics
    """
    # Calculate Sharpe ratios (assuming risk-free rate = 0)
    train_sharpe = train_returns / train_stds
    test_sharpe = test_returns / test_stds
    
    # Calculate average gap between frontiers
    return_gap = np.mean(train_returns - test_returns)
    
    metrics = {
        'train_mean_return': np.mean(train_returns),
        'train_mean_std': np.mean(train_stds),
        'train_mean_sharpe': np.mean(train_sharpe),
        'test_mean_return': np.mean(test_returns),
        'test_mean_std': np.mean(test_stds),
        'test_mean_sharpe': np.mean(test_sharpe),
        'avg_return_gap': return_gap,
        'min_train_std': np.min(train_stds),
        'min_test_std': np.min(test_stds),
        'max_train_return': np.max(train_returns),
        'max_test_return': np.max(test_returns),
    }
    
    return metrics


def run_experiment() -> Dict[str, Any]:
    """
    Run the complete Experiment 1.
    
    Returns
    -------
    results : dict
        Dictionary containing all experiment results and metrics
    """
    print("=" * 80)
    print("EXPERIMENT 1: Minimum-Variance Efficient Frontier and Overfitting")
    print("=" * 80)
    
    # Step 1: Load and prepare data
    print("\n1. Loading and preparing data...")
    X_train, X_test = load_and_prepare_data(test_size=0.2)
    print(f"   Training set: {X_train.shape[0]} periods, {X_train.shape[1]} assets")
    print(f"   Test set: {X_test.shape[0]} periods, {X_test.shape[1]} assets")
    
    # Step 2: Create optimizer
    print("\n2. Creating optimizer...")
    model = create_optimizer(
        l2_coef=0.01,
        max_weight_aapl=0.2,
        efficient_frontier_size=100
    )
    print(f"   Optimizer: MeanRisk")
    print(f"   Risk measure: VARIANCE")
    print(f"   L2 regularization: 0.01")
    print(f"   Max weight (AAPL): 0.2")
    print(f"   Efficient frontier size: 100")
    
    # Step 3: Generate efficient frontier
    print("\n3. Generating efficient frontier...")
    train_returns, train_stds, test_returns, test_stds = generate_efficient_frontier(
        model, X_train, X_test, annualization_factor=252
    )
    print(f"   Generated {len(train_returns)} portfolios")
    
    # Step 4: Calculate metrics
    print("\n4. Calculating metrics...")
    metrics = calculate_metrics(train_returns, train_stds, test_returns, test_stds)
    
    print("\n   Training Frontier:")
    print(f"     Mean Return: {metrics['train_mean_return']*100:.2f}%")
    print(f"     Mean Std Dev: {metrics['train_mean_std']*100:.2f}%")
    print(f"     Mean Sharpe: {metrics['train_mean_sharpe']:.3f}")
    
    print("\n   Test Frontier:")
    print(f"     Mean Return: {metrics['test_mean_return']*100:.2f}%")
    print(f"     Mean Std Dev: {metrics['test_mean_std']*100:.2f}%")
    print(f"     Mean Sharpe: {metrics['test_mean_sharpe']:.3f}")
    
    print(f"\n   Average Return Gap (Train - Test): {metrics['avg_return_gap']*100:.2f}%")
    
    # Step 5: Plot results
    print("\n5. Plotting efficient frontiers...")
    plot_efficient_frontiers(train_returns, train_stds, test_returns, test_stds)
    
    # Compile results
    results = {
        'experiment': 'exp_1',
        'metrics': metrics,
        'train_returns': train_returns,
        'train_stds': train_stds,
        'test_returns': test_returns,
        'test_stds': test_stds,
    }
    
    print("\n" + "=" * 80)
    print("EXPERIMENT 1 COMPLETED")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    results = run_experiment()
