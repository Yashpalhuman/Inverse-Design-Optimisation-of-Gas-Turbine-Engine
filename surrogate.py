"""Surrogate modelling utilities using scikit‑learn.

This module provides thin wrappers around common regression models
available in scikit‑learn.  Surrogates are trained to predict
performance metrics from the design variables.  The goal is to enable
fast evaluation for optimisation or sensitivity analyses after a DOE
has been run.
"""

from __future__ import annotations

from typing import List, Dict, Tuple, Any
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error


class SurrogateModel:
    """A simple wrapper around RandomForestRegressor for multi‑output targets."""
    def __init__(self, target_keys: List[str], random_state: int | None = None):
        self.target_keys = target_keys
        self.models: Dict[str, Any] = {
            key: RandomForestRegressor(n_estimators=100, random_state=random_state)
            for key in target_keys
        }

    def fit(self, X: np.ndarray, y_dict: Dict[str, np.ndarray]) -> None:
        for key in self.target_keys:
            self.models[key].fit(X, y_dict[key])

    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        preds = {}
        for key, model in self.models.items():
            preds[key] = model.predict(X)
        return preds


def prepare_data(
    results: List[Dict[str, object]],
    design_keys: List[str],
    target_keys: List[str],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Extract design and target arrays from solver results.

    Parameters
    ----------
    results : List[Dict[str, object]]
        List of dictionaries returned by :func:`run_cycle`.
    design_keys : List[str]
        Keys to extract from each design dictionary.
    target_keys : List[str]
        Keys to extract from the performance metrics.

    Returns
    -------
    Tuple[np.ndarray, Dict[str, np.ndarray]]
        ``(X, y_dict)`` where ``X`` contains the design parameters and
        ``y_dict`` maps each target key to a 1D array of values.
    """
    X = []
    y_dict = {key: [] for key in target_keys}
    for res in results:
        # Flatten design variables in the order given
        design_vec = [res.get("design", {}).get(k, 0.0) for k in design_keys]
        X.append(design_vec)
        perf = res.get("performance", {})
        for key in target_keys:
            y_dict[key].append(perf.get(key, 0.0))
    X_arr = np.array(X)
    for key in target_keys:
        y_dict[key] = np.array(y_dict[key])
    return X_arr, y_dict


def train_test_surrogate(
    X: np.ndarray,
    y_dict: Dict[str, np.ndarray],
    test_size: float = 0.2,
    random_state: int | None = None,
) -> Tuple[SurrogateModel, Dict[str, float]]:
    """Train a surrogate model and return mean absolute percentage errors.

    The data are split into training and test sets.  A RandomForest
    model is trained for each target.  Mean absolute percentage error
    (MAPE) is computed on the test set for each target.

    Parameters
    ----------
    X : np.ndarray
        Design variable array of shape (n_samples, n_features).
    y_dict : Dict[str, np.ndarray]
        Mapping from target keys to arrays of shape (n_samples,).
    test_size : float, optional
        Fraction of the data to reserve for testing.
    random_state : Optional[int]
        Random seed for reproducibility.

    Returns
    -------
    Tuple[SurrogateModel, Dict[str, float]]
        The trained surrogate model and a dictionary of MAPE values for
        each target.
    """
    train_inds, test_inds = train_test_split(
        range(X.shape[0]), test_size=test_size, random_state=random_state
    )
    X_train = X[train_inds]
    X_test = X[test_inds]
    y_train = {k: v[train_inds] for k, v in y_dict.items()}
    y_test = {k: v[test_inds] for k, v in y_dict.items()}
    model = SurrogateModel(list(y_dict.keys()), random_state=random_state)
    model.fit(X_train, y_train)
    # Compute MAPE on test set
    y_pred = model.predict(X_test)
    mape: Dict[str, float] = {}
    for key in y_dict.keys():
        mape[key] = mean_absolute_percentage_error(y_test[key], y_pred[key])
    return model, mape
