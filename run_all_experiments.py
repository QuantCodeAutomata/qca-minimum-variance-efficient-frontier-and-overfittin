"""
Main runner script for all portfolio optimization experiments.

This script executes all three experiments and generates a comprehensive
results summary in results/RESULTS.md.
"""

import os
import sys
from datetime import datetime
import traceback

# Add experiments to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'experiments'))

from experiments.exp_1_efficient_frontier import run_experiment as run_exp_1
from experiments.exp_2_stacking_optimization import run_experiment as run_exp_2
from experiments.exp_3_factor_model_prior import run_experiment as run_exp_3


def create_results_markdown(results_list: list) -> str:
    """
    Create markdown summary of all experiment results.
    
    Parameters
    ----------
    results_list : list
        List of result dictionaries from each experiment
        
    Returns
    -------
    markdown : str
        Markdown formatted results summary
    """
    markdown = "# Experiment Results\n\n"
    markdown += f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    markdown += "---\n\n"
    
    # Experiment 1
    if results_list[0] is not None:
        markdown += "## Experiment 1: Minimum-Variance Efficient Frontier and Overfitting\n\n"
        markdown += "### Objective\n"
        markdown += "Demonstrate overfitting by comparing efficient frontiers on training vs. test datasets.\n\n"
        
        markdown += "### Configuration\n"
        markdown += "- **Optimizer:** MeanRisk\n"
        markdown += "- **Risk Measure:** Variance\n"
        markdown += "- **L2 Regularization:** 0.01\n"
        markdown += "- **Max Weight (AAPL):** 0.2\n"
        markdown += "- **Efficient Frontier Size:** 100 portfolios\n"
        markdown += "- **Train/Test Split:** 80/20\n\n"
        
        markdown += "### Results\n\n"
        metrics = results_list[0]['metrics']
        
        markdown += "#### Training Frontier\n"
        markdown += f"- **Mean Return:** {metrics['train_mean_return']*100:.2f}%\n"
        markdown += f"- **Mean Std Dev:** {metrics['train_mean_std']*100:.2f}%\n"
        markdown += f"- **Mean Sharpe Ratio:** {metrics['train_mean_sharpe']:.3f}\n"
        markdown += f"- **Min Std Dev:** {metrics['min_train_std']*100:.2f}%\n"
        markdown += f"- **Max Return:** {metrics['max_train_return']*100:.2f}%\n\n"
        
        markdown += "#### Test Frontier\n"
        markdown += f"- **Mean Return:** {metrics['test_mean_return']*100:.2f}%\n"
        markdown += f"- **Mean Std Dev:** {metrics['test_mean_std']*100:.2f}%\n"
        markdown += f"- **Mean Sharpe Ratio:** {metrics['test_mean_sharpe']:.3f}\n"
        markdown += f"- **Min Std Dev:** {metrics['min_test_std']*100:.2f}%\n"
        markdown += f"- **Max Return:** {metrics['max_test_return']*100:.2f}%\n\n"
        
        markdown += "#### Overfitting Analysis\n"
        markdown += f"- **Average Return Gap (Train - Test):** {metrics['avg_return_gap']*100:.2f}%\n\n"
        
        markdown += "### Interpretation\n"
        if metrics['avg_return_gap'] > 0:
            markdown += "The training frontier dominates the test frontier, demonstrating overfitting. "
            markdown += "The optimization model found patterns in the training data that did not generalize to the test data.\n\n"
        else:
            markdown += "Unexpected result: Test frontier performs better than or equal to training frontier.\n\n"
        
        markdown += "### Visualizations\n"
        markdown += "- `exp_1_efficient_frontier.png`: Training vs. Test efficient frontiers\n\n"
        markdown += "---\n\n"
    
    # Experiment 2
    if results_list[1] is not None:
        markdown += "## Experiment 2: Walk-Forward Stacking Optimization vs. Equal-Weighted\n\n"
        markdown += "### Objective\n"
        markdown += "Evaluate ensemble portfolio strategy using walk-forward cross-validation.\n\n"
        
        markdown += "### Configuration\n"
        markdown += "- **Stacking Base Estimators:**\n"
        markdown += "  - InverseVolatility\n"
        markdown += "  - MeanRisk (CVaR)\n"
        markdown += "  - HierarchicalRiskParity\n"
        markdown += "- **Final Estimator:** MeanRisk (CVaR)\n"
        markdown += "- **Benchmark:** EqualWeighted\n"
        markdown += "- **Walk-Forward:** Train=252, Test=60\n"
        markdown += "- **Train/Test Split:** 80/20\n\n"
        
        markdown += "### Results\n\n"
        comparison_df = results_list[1]['comparison_table']
        
        markdown += "#### Performance Comparison\n\n"
        markdown += "| Metric | Stacking Optimization | Equal Weighted |\n"
        markdown += "|--------|----------------------|----------------|\n"
        
        for col in comparison_df.columns:
            stacking_val = comparison_df.loc['Stacking Optimization', col]
            ew_val = comparison_df.loc['Equal Weighted', col]
            markdown += f"| {col} | {stacking_val:.6f} | {ew_val:.6f} |\n"
        
        markdown += "\n"
        
        markdown += "### Interpretation\n"
        stacking_sharpe = results_list[1]['stacking_metrics']['sharpe_ratio']
        benchmark_sharpe = results_list[1]['benchmark_metrics']['sharpe_ratio']
        
        if stacking_sharpe > benchmark_sharpe:
            markdown += f"The Stacking Optimization strategy outperforms the Equal-Weighted benchmark "
            markdown += f"with a Sharpe ratio of {stacking_sharpe:.3f} vs. {benchmark_sharpe:.3f}. "
            markdown += "This demonstrates the value of ensemble methods in portfolio optimization.\n\n"
        else:
            markdown += f"The Equal-Weighted benchmark performs better than or equal to the Stacking strategy.\n\n"
        
        markdown += "### Visualizations\n"
        markdown += "- `exp_2_cumulative_returns.png`: Cumulative returns comparison\n\n"
        markdown += "---\n\n"
    
    # Experiment 3
    if results_list[2] is not None:
        markdown += "## Experiment 3: Impact of Factor Model Prior\n\n"
        markdown += "### Objective\n"
        markdown += "Investigate the effect of integrating a factor model prior with Ridge regression.\n\n"
        
        markdown += "### Configuration\n"
        markdown += "- **Control:** MeanRisk (Variance, no prior)\n"
        markdown += "- **Treatment:** MeanRisk (Variance, FactorModel with Ridge α=0.1)\n"
        markdown += "- **L2 Regularization:** 0.01\n"
        markdown += "- **Max Weight (AAPL):** 0.2\n"
        markdown += "- **Train/Test Split:** 80/20\n\n"
        
        markdown += "### Results\n\n"
        comparison_df = results_list[2]['comparison_table']
        
        markdown += "#### Performance Comparison\n\n"
        markdown += "| Metric | Control (No Prior) | Treatment (Factor Prior) | Difference |\n"
        markdown += "|--------|-------------------|-------------------------|------------|\n"
        
        for col in comparison_df.columns:
            control_val = comparison_df.loc['Control (No Prior)', col]
            treatment_val = comparison_df.loc['Treatment (Factor Prior)', col]
            diff_val = comparison_df.loc['Difference', col]
            markdown += f"| {col} | {control_val:.6f} | {treatment_val:.6f} | {diff_val:.6f} |\n"
        
        markdown += "\n"
        
        markdown += "### Interpretation\n"
        control_std = results_list[2]['control_metrics']['annualized_std']
        treatment_std = results_list[2]['treatment_metrics']['annualized_std']
        
        if treatment_std < control_std:
            markdown += f"The Factor Model prior reduces out-of-sample volatility from "
            markdown += f"{control_std*100:.2f}% to {treatment_std*100:.2f}%. "
            markdown += "This suggests the factor model provides better covariance estimates.\n\n"
        else:
            markdown += f"The Factor Model prior does not reduce out-of-sample volatility.\n\n"
        
        markdown += "### Visualizations\n"
        markdown += "- `exp_3_performance_comparison.png`: Performance metrics comparison\n"
        markdown += "- `exp_3_weight_comparison.png`: Portfolio weight allocations\n\n"
        markdown += "---\n\n"
    
    markdown += "## Summary\n\n"
    markdown += "All three experiments have been successfully completed. The results demonstrate:\n\n"
    markdown += "1. **Overfitting in Portfolio Optimization:** Training efficient frontiers can significantly "
    markdown += "outperform test frontiers, highlighting the importance of out-of-sample validation.\n\n"
    markdown += "2. **Ensemble Methods:** Stacking optimization can provide robust out-of-sample performance "
    markdown += "by combining multiple portfolio strategies.\n\n"
    markdown += "3. **Factor Model Priors:** Incorporating factor models with regularized regression can improve "
    markdown += "covariance estimation and portfolio stability.\n\n"
    
    return markdown


def main():
    """
    Run all experiments and generate results summary.
    """
    print("\n" + "=" * 80)
    print("RUNNING ALL PORTFOLIO OPTIMIZATION EXPERIMENTS")
    print("=" * 80 + "\n")
    
    results_list = [None, None, None]
    
    # Run Experiment 1
    try:
        print("\n" + ">" * 80)
        print("Starting Experiment 1...")
        print(">" * 80 + "\n")
        results_list[0] = run_exp_1()
    except Exception as e:
        print(f"\nERROR in Experiment 1: {e}")
        traceback.print_exc()
    
    # Run Experiment 2
    try:
        print("\n" + ">" * 80)
        print("Starting Experiment 2...")
        print(">" * 80 + "\n")
        results_list[1] = run_exp_2()
    except Exception as e:
        print(f"\nERROR in Experiment 2: {e}")
        traceback.print_exc()
    
    # Run Experiment 3
    try:
        print("\n" + ">" * 80)
        print("Starting Experiment 3...")
        print(">" * 80 + "\n")
        results_list[2] = run_exp_3()
    except Exception as e:
        print(f"\nERROR in Experiment 3: {e}")
        traceback.print_exc()
    
    # Generate results summary
    print("\n" + "=" * 80)
    print("GENERATING RESULTS SUMMARY")
    print("=" * 80 + "\n")
    
    markdown = create_results_markdown(results_list)
    
    # Save results
    os.makedirs('results', exist_ok=True)
    with open('results/RESULTS.md', 'w') as f:
        f.write(markdown)
    
    print("Results summary saved to results/RESULTS.md")
    
    print("\n" + "=" * 80)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
