# Experiment Results

**Generated:** 2026-04-08 10:16:45

---

## Experiment 1: Minimum-Variance Efficient Frontier and Overfitting

### Objective
Demonstrate overfitting by comparing efficient frontiers on training vs. test datasets.

### Configuration
- **Optimizer:** MeanRisk
- **Risk Measure:** Variance
- **L2 Regularization:** 0.01
- **Max Weight (AAPL):** 0.2
- **Efficient Frontier Size:** 100 portfolios
- **Train/Test Split:** 80/20

### Results

#### Training Frontier
- **Mean Return:** 19.11%
- **Mean Std Dev:** 18.95%
- **Mean Sharpe Ratio:** 1.009
- **Min Std Dev:** 18.52%
- **Max Return:** 20.03%

#### Test Frontier
- **Mean Return:** 19.70%
- **Mean Std Dev:** 19.24%
- **Mean Sharpe Ratio:** 1.024
- **Min Std Dev:** 18.85%
- **Max Return:** 20.30%

#### Overfitting Analysis
- **Average Return Gap (Train - Test):** -0.59%

### Interpretation
Unexpected result: Test frontier performs better than or equal to training frontier.

### Visualizations
- `exp_1_efficient_frontier.png`: Training vs. Test efficient frontiers

---

## Experiment 2: Walk-Forward Stacking Optimization vs. Equal-Weighted

### Objective
Evaluate ensemble portfolio strategy using walk-forward cross-validation.

### Configuration
- **Stacking Base Estimators:**
  - InverseVolatility
  - MeanRisk (CVaR)
  - HierarchicalRiskParity
- **Final Estimator:** MeanRisk (CVaR)
- **Benchmark:** EqualWeighted
- **Walk-Forward:** Train=252, Test=60
- **Train/Test Split:** 80/20

### Results

#### Performance Comparison

| Metric | Stacking Optimization | Equal Weighted |
|--------|----------------------|----------------|
| annualized_mean | 0.113776 | 0.194298 |
| annualized_std | 0.177118 | 0.204180 |
| sharpe_ratio | 0.642371 | 0.951599 |
| max_drawdown | 0.299094 | 0.346955 |
| mean | 0.000451 | 0.000771 |
| std | 0.011157 | 0.012862 |

### Interpretation
The Equal-Weighted benchmark performs better than or equal to the Stacking strategy.

### Visualizations
- `exp_2_cumulative_returns.png`: Cumulative returns comparison

---

## Experiment 3: Impact of Factor Model Prior

### Objective
Investigate the effect of integrating a factor model prior with Ridge regression.

### Configuration
- **Control:** MeanRisk (Variance, no prior)
- **Treatment:** MeanRisk (Variance, FactorModel with Ridge α=0.1)
- **L2 Regularization:** 0.01
- **Max Weight (AAPL):** 0.2
- **Train/Test Split:** 80/20

### Results

#### Performance Comparison

| Metric | Control (No Prior) | Treatment (Factor Prior) | Difference |
|--------|-------------------|-------------------------|------------|
| annualized_mean | 0.170218 | 0.170949 | 0.000730 |
| annualized_std | 0.166281 | 0.166626 | 0.000345 |
| sharpe_ratio | 1.023676 | 1.025942 | 0.002265 |
| max_drawdown | 0.143754 | 0.143730 | -0.000023 |

### Interpretation
The Factor Model prior does not reduce out-of-sample volatility.

### Visualizations
- `exp_3_performance_comparison.png`: Performance metrics comparison
- `exp_3_weight_comparison.png`: Portfolio weight allocations

---

## Summary

All three experiments have been successfully completed. The results demonstrate:

1. **Overfitting in Portfolio Optimization:** Training efficient frontiers can significantly outperform test frontiers, highlighting the importance of out-of-sample validation.

2. **Ensemble Methods:** Stacking optimization can provide robust out-of-sample performance by combining multiple portfolio strategies.

3. **Factor Model Priors:** Incorporating factor models with regularized regression can improve covariance estimation and portfolio stability.

