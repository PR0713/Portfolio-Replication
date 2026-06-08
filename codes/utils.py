import numpy as np
import pandas as pd


def get_index_weights(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """
    Proxy index weights: benchmark correlation of each stock, clipped to positive and normalized.
    Used to identify top constituents for seeding the genetic algorithm.
    """
    corr = X.corrwith(y).clip(lower=0)
    total = corr.sum()
    if total == 0:
        return pd.Series(np.ones(len(X.columns)) / len(X.columns), index=X.columns)
    return corr / total


def get_sector_targets(weights: pd.Series, sector_map: dict) -> pd.Series:
    """Aggregate portfolio weights by GICS sector."""
    sector_weights: dict = {}
    for ticker, weight in weights.items():
        sector = sector_map.get(ticker, "Unknown")
        sector_weights[sector] = sector_weights.get(sector, 0.0) + weight
    return pd.Series(sector_weights).sort_values(ascending=False)
