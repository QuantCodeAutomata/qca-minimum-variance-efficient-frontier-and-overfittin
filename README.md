# Minimum-Variance Efficient Frontier and Overfitting Demonstration

This repository implements three quantitative finance experiments focused on portfolio optimization, overfitting analysis, and the impact of factor models on portfolio construction.

## Experiments

### Experiment 1: Minimum-Variance Efficient Frontier and Overfitting Demonstration
Reproduces a constrained minimum-variance portfolio optimization to empirically demonstrate overfitting by comparing efficient frontiers on training vs. test datasets.

**Key Features:**
- Mean-Risk optimizer with variance risk measure
- L2 regularization (λ=0.01)
- Maximum weight constraint (AAPL ≤ 0.2)
- 100-point efficient frontier generation
- Train/test performance comparison

### Experiment 2: Walk-Forward Evaluation of Stacking Optimization
Evaluates an ensemble portfolio strategy using walk-forward cross-validation against an equal-weighted benchmark.

**Key Features:**
- StackingOptimization with multiple base estimators
- Walk-forward cross-validation (train=252, test=60)
- Out-of-sample performance evaluation
- Comparison with EqualWeighted benchmark

### Experiment 3: Impact Analysis of Factor Model Prior
Investigates the effect of integrating a factor model prior with ridge regression into minimum-variance portfolio optimization.

**Key Features:**
- FactorModel prior with Ridge regression (α=0.1)
- Comparison of portfolios with/without factor prior
- Out-of-sample performance analysis
- Weight allocation comparison

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run individual experiments:

```bash
python experiments/exp_1_efficient_frontier.py
python experiments/exp_2_stacking_optimization.py
python experiments/exp_3_factor_model_prior.py
```

Run all experiments:

```bash
python run_all_experiments.py
```

Run tests:

```bash
pytest tests/ -v
```

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── experiments/
│   ├── __init__.py
│   ├── exp_1_efficient_frontier.py
│   ├── exp_2_stacking_optimization.py
│   └── exp_3_factor_model_prior.py
├── tests/
│   ├── __init__.py
│   ├── test_exp_1.py
│   ├── test_exp_2.py
│   └── test_exp_3.py
├── results/
│   └── RESULTS.md
└── run_all_experiments.py
```

## Requirements

- Python 3.8+
- skfolio >= 0.1
- numpy >= 1.26.4
- pandas >= 2.2.2
- scipy >= 1.14.1
- scikit-learn >= 1.5.1
- matplotlib
- seaborn

## Results

All experiment results, including performance metrics and visualizations, are saved in the `results/` directory. See `results/RESULTS.md` for a comprehensive summary.

## Methodology

All experiments strictly follow the methodologies described in the research paper, including:
- Exact parameter values as specified
- Precise sequence of operations
- Specific data cleaning and filtering steps
- Mathematical formulations as written

## License

MIT License
