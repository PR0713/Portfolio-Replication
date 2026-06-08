# S&P 500 Sparse Index Tracking Portfolio

Replicates the S&P 500 using a small subset of its constituents (~500 stocks → k stocks). Five stock-selection methods are benchmarked on the same dataset with a consistent evaluation framework.

## Methods

| Notebook | Method | Key Idea |
|---|---|---|
| `lasso_tracking_portfolio_sp500.ipynb` | LASSO | Sparse regression; L1 penalty naturally zeros out stocks |
| `genetic_algo_tracking_portfolio_sp500.ipynb` | Genetic Algorithm | Evolutionary search over stock subsets + CVXPY weight optimization |
| `autoencoder_tracking_portfolio_sp500.ipynb` | Autoencoder | Ranks stocks by reconstruction communality and latent factor correlation |
| `greedy_tracking_portfolio_sp500.ipynb` | Greedy | Three variants: TE minimization, correlation+diversity, beta matching |
| `clustering_tracking_portfolio_sp500.ipynb` | Clustering | t-SNE embedding → K-Means / Affinity Propagation; one stock per cluster |

## Results (Holdout, k = 50)

| Method | Annualized TE | Information Ratio |
|---|---|---|
| LASSO | ~4.6% | 0.65 |
| Greedy TE Min | ~3.4% | -0.86 |
| Clustering (K-Means) | ~6.4% | 1.92 |
| Autoencoder (Hybrid) | ~7.6% | -0.38 |
| Genetic Algorithm | ~5.5% | — |

Each notebook also reports sparsity vs. TE trade-off curves (k = 10 to 100) and sector drift vs. the true S&P 500 sector weights.

### Sparsity vs Tracking Error

| LASSO | Greedy |
|---|---|
| ![LASSO](assets/lasso_sparsity_te.png) | ![Greedy](assets/greedy_sparsity_te.png) |

| Clustering | Autoencoder |
|---|---|
| ![Clustering](assets/clustering_sparsity_te.png) | ![Autoencoder](assets/autoencoder_sparsity_te.png) |

### Cumulative Returns (LASSO, Holdout)

![LASSO Cumulative Returns](assets/lasso_cumulative_returns.png)

## Data

~560 S&P 500 constituent daily OHLCV CSVs + `^GSPC.csv` benchmark. Notebooks were run on Google Colab with data stored in Google Drive (`/content/drive/MyDrive/Mega/`). Update `DATA_DIR` in each notebook to point to your local data directory.

**Date split:**
- Fit: 2020–2024
- Selection: Jan–Jun 2025
- Holdout: Jul–Dec 2025 (out-of-sample)

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib cvxpy torch yfinance tqdm lxml
```

## Files

- `Problem_Statement.pdf` — original assignment specification
- `Solution_Report.pdf` — submitted report with full methodology and results
- `codes/utils.py` — shared utilities used by the genetic algorithm notebook

## Key Techniques

- Long-only simplex weight optimization (CVXPY, `sum(w) = 1, w ≥ 0`)
- Annualized tracking error and information ratio as primary KPIs
- Market-cap weighted sector drift analysis (Wikipedia + yfinance fallback)
- Proper walk-forward split to avoid lookahead bias
