import numpy as np
from typing import Optional


class LogisticRegression:
    """
    Binary Logistic Regression trained via gradient descent using only numpy.

    Algorithm (fit):
    - Optionally add an intercept column to X.
    - Initialize weights to zeros.
    - Iterate up to `max_iter`:
        p = sigmoid(X @ w)
        gradient = X.T @ (p - y) / n + l2 * [0.., w_without_intercept]
        w := w - learning_rate * gradient
        Stop early if change in loss <= tol.

    Notes:
    - This implementation supports binary labels only. Labels are mapped to {0, 1}.
    - The returned predictions use the original label values.
    - We use numerically stable sigmoid and log-loss computations.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-6,
        fit_intercept: bool = True,
        l2: float = 0.0,
    ) -> None:
        """
        Initialize the estimator.

        Algorithm summary: parameter storage and validation only.

        Args:
            learning_rate: Step size for gradient descent (positive float).
            max_iter: Maximum iterations.
            tol: Convergence threshold on loss improvement.
            fit_intercept: Whether to include an intercept term.
            l2: L2 regularization strength (applied to weights, not intercept).

        Raises:
            ValueError: If parameters are invalid.
        """
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")

        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)

        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[float] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """
        Fit the logistic regression model on (X, y).

        Algorithm:
        - Validate X and y; map labels to {0, 1} storing original `classes_`.
        - Build design matrix (optionally add ones column for intercept).
        - Run gradient descent with L2 penalty on weights (not intercept).
        - Use stable sigmoid and loss computations; early-stop by `tol`.

        Args:
            X: numpy.ndarray, shape (n_samples, n_features). Numeric.
            y: numpy.ndarray, shape (n_samples,). Two unique values (binary).

        Returns:
            self

        Raises:
            TypeError/ValueError: On invalid inputs or non-binary labels.
        """
        # Validate inputs
        Xc = self._validate_X(X)
        y_raw = self._validate_y(y, expected_len=Xc.shape[0])

        # Map labels to {0, 1}
        unique = np.unique(y_raw)
        if unique.shape[0] != 2:
            raise ValueError("LogisticRegression supports binary classification only")
        self.classes_ = unique
        label_to_bin = {unique[0]: 0, unique[1]: 1}
        y_bin = np.array([label_to_bin[val] for val in y_raw], dtype=np.float64)

        #  design matrix
        if self.fit_intercept:
            ones = np.ones((Xc.shape[0], 1), dtype=np.float64)
            X_design = np.hstack([Xc, ones])
        else:
            X_design = Xc

        n_features = X_design.shape[1]
        w = np.zeros(n_features, dtype=np.float64)

        prev_loss = np.inf
        for _ in range(self.max_iter):
            # Compute predicted probabilities
            logits = X_design @ w
            p = self._sigmoid(logits)

            # Gradient (add L2 on weights but not on intercept)
            error = p - y_bin
            grad = (X_design.T @ error) / X_design.shape[0]
            if self.fit_intercept:
                grad[:-1] += self.l2 * w[:-1]
            else:
                grad += self.l2 * w

            # Update step
            w -= self.learning_rate * grad

            # Compute loss and check convergence
            loss = self._log_loss(y_bin, p, w)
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

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of the positive class (classes_[1]) for each sample.

        Algorithm:
        - Validate model and X; compute sigmoid(X @ w + b).

        Args:
            X: numpy.ndarray, shape (n_samples, n_features).

        Returns:
            proba: numpy.ndarray of shape (n_samples,), probability of classes_[1].

        Raises:
            ValueError: If called before fit or if inputs invalid.
        """
        if self.coef_ is None or self.intercept_ is None:
            raise ValueError("Model is not fitted. Call fit(X, y) first.")
        Xc = self._validate_X(X)
        logits = Xc @ self.coef_ + self.intercept_
        return self._sigmoid(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X using a threshold of 0.5.

        Algorithm:
        - proba = predict_proba(X); label = classes_[1] if proba >= 0.5 else classes_[0].

        Args:
            X: numpy.ndarray, shape (n_samples, n_features).

        Returns:
            y_pred: numpy.ndarray, shape (n_samples,), labels from `classes_`.
        """
        proba = self.predict_proba(X)
        labels = np.where(proba >= 0.5, self.classes_[1], self.classes_[0])
        return labels

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """
        Numerically stable sigmoid function.

        Algorithm:
        - Clip z to [-40, 40] to avoid overflow, then compute 1 / (1 + exp(-z)).

        Args:
            z: numpy.ndarray of any shape.

        Returns:
            s: numpy.ndarray with same shape as z, values in (0, 1).
        """
        zc = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-zc))

    def _log_loss(self, y_true: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
        """
        Compute binary cross-entropy loss with L2 regularization.

        Algorithm:
        - loss = -mean(y*log(p) + (1-y)*log(1-p)) + 0.5*l2*||w||^2 (no intercept penalty).

        Args:
            y_true: numpy.ndarray (n_samples,), values in {0, 1}.
            p: numpy.ndarray (n_samples,), predicted probabilities in (0, 1).
            w: numpy.ndarray (n_features [+1 if intercept]).

        Returns:
            loss: float
        """
        eps = 1e-12
        p_safe = np.clip(p, eps, 1.0 - eps)
        ce = -np.mean(y_true * np.log(p_safe) + (1.0 - y_true) * np.log(1.0 - p_safe))
        if self.fit_intercept:
            reg = 0.5 * self.l2 * float(np.sum(w[:-1] * w[:-1]))
        else:
            reg = 0.5 * self.l2 * float(np.sum(w * w))
        return ce + reg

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
        Ensure y is a 1D numpy array of length expected_len.

        Algorithm:
        - Type and shape checks; cast to float64 for arithmetic.

        Args:
            y: numpy.ndarray, shape (n_samples,). Numeric or label-like.
            expected_len: Expected length to match X.

        Returns:
            yc: numpy.ndarray float64 copy of y.

        Raises:
            TypeError/ValueError: On invalid inputs.
        """
        if not isinstance(y, np.ndarray):
            raise TypeError("y must be a numpy.ndarray")
        if y.ndim != 1 or y.shape[0] != expected_len:
            raise ValueError("y must be 1D and match the number of samples in X")
        return y.astype(np.float64, copy=True)


if __name__ == "__main__":
    # Demo: Binary classification - Email Spam Detection
    # Features: [num_links, num_exclamation_marks]
    # Simple rule: Spam if num_links > 3 OR num_exclamation_marks > 2
    rng = np.random.default_rng(7)
    n_samples = 150

    # Generate training data
    # Normal emails: few links (0-3), few exclamation marks (0-2)
    normal_links = rng.integers(0, 4, size=n_samples // 2)
    normal_exclaim = rng.integers(0, 3, size=n_samples // 2)
    X_normal = np.column_stack([normal_links, normal_exclaim])
    y_normal = np.zeros(n_samples // 2, dtype=int)

    # Spam emails: many links (3-10) or many exclamation marks (2-8)
    spam_links = rng.integers(3, 11, size=n_samples // 2)
    spam_exclaim = rng.integers(2, 9, size=n_samples // 2)
    X_spam = np.column_stack([spam_links, spam_exclaim])
    y_spam = np.ones(n_samples // 2, dtype=int)

    # Combine and shuffle
    X_demo = np.vstack([X_normal, X_spam]).astype(np.float64)
    y_demo = np.hstack([y_normal, y_spam])
    shuffle_idx = rng.permutation(n_samples)
    X_demo = X_demo[shuffle_idx]
    y_demo = y_demo[shuffle_idx]

    model = LogisticRegression(learning_rate=0.1, max_iter=2000, tol=1e-7, l2=1e-4)
    model.fit(X_demo, y_demo)

    # Test predictions
    test_cases = np.array([
        [1.0, 1.0],  # Few links, few exclamations -> Normal
        [8.0, 5.0],  # Many links, many exclamations -> Spam
        [2.0, 0.0],  # Few of both -> Normal
        [5.0, 6.0],  # Many of both -> Spam
    ])

    print("Demo: Email Spam Detection (Logistic Regression)")
    print("Features: [num_links, num_exclamation_marks]\n")
    print("Test Cases:")
    for features, pred, prob in zip(test_cases, model.predict(test_cases), model.predict_proba(test_cases)):
        result = "Spam" if pred == 1 else "Normal"
        print(f"  Links: {int(features[0])}, Exclamations: {int(features[1])} -> {result} (prob: {prob:.3f})")


