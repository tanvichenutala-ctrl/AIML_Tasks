from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


@dataclass(frozen=True)
class ModelComparison:
    """Train and test MSE comparison for linear vs deep tree regressors."""

    linear_train_mse: float
    linear_test_mse: float
    tree_train_mse: float
    tree_test_mse: float


def run_overfitting_comparison(seed: int = 42) -> ModelComparison:
    """Fit LinearRegression and a deep DecisionTreeRegressor on noisy linear data."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, 60).reshape(-1, 1)
    noise = rng.normal(0.0, 1.5, size=x.shape[0])
    y = 2.0 * x[:, 0] + 1.0 + noise

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=seed
    )

    linear = LinearRegression()
    linear.fit(x_train, y_train)

    deep_tree = DecisionTreeRegressor(max_depth=None, random_state=seed)
    deep_tree.fit(x_train, y_train)

    return ModelComparison(
        linear_train_mse=float(mean_squared_error(y_train, linear.predict(x_train))),
        linear_test_mse=float(mean_squared_error(y_test, linear.predict(x_test))),
        tree_train_mse=float(mean_squared_error(y_train, deep_tree.predict(x_train))),
        tree_test_mse=float(mean_squared_error(y_test, deep_tree.predict(x_test))),
    )


def main() -> None:
    result = run_overfitting_comparison()
    print("ML Overfitting Comparison (MSE — lower is better)")
    print(
        f"LinearRegression      -> train MSE: {result.linear_train_mse:.4f}, "
        f"test MSE: {result.linear_test_mse:.4f}"
    )
    print(
        f"DecisionTreeRegressor -> train MSE: {result.tree_train_mse:.4f}, "
        f"test MSE: {result.tree_test_mse:.4f}"
    )
    overfits = (
        result.tree_train_mse < result.linear_train_mse
        and result.tree_test_mse > result.tree_train_mse
    )
    print(f"Deep tree overfits training noise: {overfits}")


if __name__ == "__main__":
    main()
