
import numpy as np
from typing import Optional


class LinearRegression:
    """
    Linear Regression using Gradient Descent with only numpy.

    Algorithm (gradient descent):
    - Initialize weights w to zeros.
    - For each iteration up to max_iter:
        1. Compute predictions: y_pred = X @ w
        2. Compute loss: MSE = mean((y - y_pred)^2)
        3. Compute gradient: grad = -2/n * X.T @ (y - y_pred)
        4. Update weights: w = w - learning_rate * grad
        5. Stop early if loss change <= tol
    - If fit_intercept=True, add a column of ones to X for the bias term.

    Notes:
    - Inputs must be numpy arrays. We fail fast on invalid shapes/dtypes.
    - Uses gradient descent instead of closed-form solution to demonstrate ML fundamentals.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
        fit_intercept: bool = True,
    ) -> None:
        """
        Initialize the estimator.

        Algorithm summary: parameter storage and validation.

        Args:
            learning_rate: Step size for gradient descent (positive float).
            max_iter: Maximum number of iterations.
            tol: Convergence threshold on loss improvement.
            fit_intercept: Whether to fit an intercept term.

        Raises:
            ValueError: If parameters are invalid.
        """
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if tol <= 0:
            raise ValueError("tol must be positive")

        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.fit_intercept = bool(fit_intercept)
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[float] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """
        Fit the linear model to data (X, y) using gradient descent.

        Algorithm:
        - Validate X (2D) and y (1D) and cast to float64.
        - Construct design matrix (optionally add ones column for intercept).
        - Initialize weights w to zeros.
        - Iterate gradient descent:
            * Compute predictions: y_pred = X_design @ w
            * Compute mean squared error loss
            * Compute gradient: (X_design.T @ (y_pred - y)) / n_samples
            * Update weights: w -= learning_rate * gradient
            * Check convergence: stop if loss improvement <= tol
        - Extract coef_ and intercept_ from learned weights.

        Args:
            X: numpy.ndarray of shape (n_samples, n_features), numeric.
            y: numpy.ndarray of shape (n_samples,), numeric.

        Returns:
            self

        Raises:
            TypeError/ValueError: On invalid inputs or mismatched shapes.
        """
        # Validate and cast inputs to float64
        Xc = self._validate_X(X)
        yc = self._validate_y(y, expected_len=Xc.shape[0])

        # Build design matrix
        if self.fit_intercept:
            ones = np.ones((Xc.shape[0], 1), dtype=np.float64)
            X_design = np.hstack([Xc, ones])
        else:
            X_design = Xc

        n_samples = X_design.shape[0]
        n_features = X_design.shape[1]
        w = np.zeros(n_features, dtype=np.float64)

        prev_loss = np.inf
        for _ in range(self.max_iter):
            # Forward pass: compute predictions
            y_pred = X_design @ w

            # Compute mean squared error loss
            loss = float(np.mean((yc - y_pred) ** 2))

            # Compute gradient of MSE with respect to w
            # d/dw MSE = d/dw mean((y - Xw)^2) = -2/n * X.T @ (y - Xw)
            gradient = (X_design.T @ (y_pred - yc)) / n_samples

            # Update weights
            w -= self.learning_rate * gradient

            # Check convergence
            if prev_loss - loss <= self.tol:
                break
            prev_loss = loss

        if self.fit_intercept:
            self.coef_ = w[:-1]
            self.intercept_ = float(w[-1])
        else:
            self.coef_ = w
            self.intercept_ = 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values for X.

        Algorithm:
        - Validate X; compute X @ coef_ + intercept.

        Args:
            X: numpy.ndarray of shape (n_samples, n_features).

        Returns:
            y_pred: numpy.ndarray of shape (n_samples,).

        Raises:
            ValueError: If called before fit.
        """
        if self.coef_ is None or self.intercept_ is None:
            raise ValueError("Model is not fitted. Call fit(X, y) before predict(X).")
        Xc = self._validate_X(X)
        return Xc @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute coefficient of determination R^2 of the prediction.

        Algorithm:
        - R^2 = 1 - SS_res / SS_tot, with SS_res = sum((y - y_pred)^2) and
          SS_tot = sum((y - mean(y))^2).

        Args:
            X: numpy.ndarray (n_samples, n_features)
            y: numpy.ndarray (n_samples,)

        Returns:
            r2: float in [-inf, 1]

        Raises:
            ValueError: If called before fit or if inputs invalid.
        """
        y_true = self._validate_y(y, expected_len=self._validate_X(X).shape[0])
        y_pred = self.predict(X)
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot == 0.0:
            return 0.0
        return 1.0 - ss_res / ss_tot

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        """
        Ensure X is a 2D numpy array with numeric dtype; return float64 copy.

        Algorithm:
        - Type and shape checks; cast to float64.

        Args:
            X: numpy.ndarray, shape (n_samples, n_features). Numeric.

        Returns:
            Xc: float64 copy of X.

        Raises:
            TypeError/ValueError: On invalid inputs.
        """
        if not isinstance(X, np.ndarray):
            raise TypeError("X must be a numpy.ndarray")
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be 2D with shape (n_samples, n_features) and non-empty")
        return X.astype(np.float64, copy=True)

    @staticmethod
    def _validate_y(y: np.ndarray, expected_len: int) -> np.ndarray:
        """
        Ensure y is a 1D numeric numpy array of length `expected_len`.

        Algorithm:
        - Type and shape checks; cast to float64.

        Args:
            y: numpy.ndarray, shape (n_samples,). Numeric.
            expected_len: Expected number of samples to match X.

        Returns:
            yc: float64 copy of y.

        Raises:
            TypeError/ValueError: On invalid inputs.
        """
        if not isinstance(y, np.ndarray):
            raise TypeError("y must be a numpy.ndarray")
        if y.ndim != 1 or y.shape[0] != expected_len:
            raise ValueError("y must be 1D and match the number of samples in X")
        if not np.issubdtype(y.dtype, np.number):
            raise TypeError("y must be numeric")
        return y.astype(np.float64, copy=True)


if __name__ == "__main__":
    # Demo: recover true coefficients from linear function with small noise
    # True function: y = 2.5*x1 - 1.8*x2 + 0.9*x3 + 3.2 + noise
    rng = np.random.default_rng(123)
    n_samples, n_features = 200, 3

    true_coef = np.array([2.5, -1.8, 0.9])
    true_intercept = 3.2

    # Generate features from uniform distribution for better coverage
    X_demo = rng.uniform(-5.0, 5.0, size=(n_samples, n_features))

    # Small Gaussian noise so learned coefficients match true ones
    noise = rng.normal(0.0, 0.05, size=n_samples)
    y_demo = X_demo @ true_coef + true_intercept + noise

    model = LinearRegression(learning_rate=0.01, max_iter=5000, fit_intercept=True)
    model.fit(X_demo, y_demo)

    print("True coefficients:", true_coef)
    print("Learned coef:     ", model.coef_)
    print("\nTrue intercept:", true_intercept)
    print("Learned intercept:", model.intercept_)
    print("\nR^2 score:", model.score(X_demo, y_demo))


