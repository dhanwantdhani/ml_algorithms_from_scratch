import numpy as np
from typing import Optional


class GaussianNaiveBayes:
    """
    Gaussian Naive Bayes (GNB) classifier using only numpy.

    Algorithm (fit):
    - For each class c:
        prior[c] = count(c) / n
        mean[c, j] = mean of feature j among samples with class c
        var[c, j]  = variance of feature j among samples with class c (with epsilon for stability)
    - We assume features are conditionally independent given the class.

    Algorithm (predict):
    - For each sample x:
        log_prob[c] = log(prior[c]) + sum_j log N(x_j | mean[c, j], var[c, j])
      Choose class with maximum log_prob.

    Notes:
    - We compute in log-domain for numerical stability and add epsilon to variances.
    - Only supports classification with discrete labels; labels returned are original values.
    """

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        """
        Initialize the estimator.

        Algorithm summary: store smoothing parameter.

        Args:
            var_smoothing: Small value added to feature variances for numerical stability.

        Raises:
            ValueError: If var_smoothing <= 0.
        """
        if var_smoothing <= 0:
            raise ValueError("var_smoothing must be positive")
        self.var_smoothing = float(var_smoothing)

        self.classes_: Optional[np.ndarray] = None
        self.class_prior_: Optional[np.ndarray] = None
        self.theta_: Optional[np.ndarray] = None  # means per class and feature
        self.var_: Optional[np.ndarray] = None    # variances per class and feature

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        """
        Estimate class priors and per-class Gaussian parameters.

        Algorithm:
        - Validate X and y; enumerate classes and compute priors, means, variances.

        Args:
            X: numpy.ndarray, shape (n_samples, n_features). Numeric.
            y: numpy.ndarray, shape (n_samples,). Discrete labels.

        Returns:
            self

        Raises:
            TypeError/ValueError: On invalid inputs or mismatched shapes.
        """
        Xc = self._validate_X(X)
        if not isinstance(y, np.ndarray):
            raise TypeError("y must be a numpy.ndarray")
        if y.ndim != 1 or y.shape[0] != Xc.shape[0]:
            raise ValueError("y must be 1D and match number of samples in X")

        classes = np.unique(y)
        self.classes_ = classes
        n_classes = classes.shape[0]
        n_features = Xc.shape[1]

        class_prior = np.zeros(n_classes, dtype=np.float64)
        theta = np.zeros((n_classes, n_features), dtype=np.float64)
        var = np.zeros((n_classes, n_features), dtype=np.float64)

        for idx, c in enumerate(classes):
            mask = (y == c)
            X_c = Xc[mask]
            if X_c.shape[0] == 0:
                raise ValueError("Class with zero samples encountered")
            class_prior[idx] = X_c.shape[0] / Xc.shape[0]
            theta[idx] = X_c.mean(axis=0)
            # Used population variance (ddof=0) with smoothing to avoid zeros
            var[idx] = X_c.var(axis=0) + self.var_smoothing

        self.class_prior_ = class_prior
        self.theta_ = theta
        self.var_ = var
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X.

        Algorithm:
        - Compute log-posteriors for each class using Gaussian likelihoods and priors.
        - Return class with maximum log-posterior per sample.

        Args:
            X: numpy.ndarray, shape (n_samples, n_features).

        Returns:
            y_pred: numpy.ndarray, shape (n_samples,), labels from `classes_`.

        Raises:
            ValueError: If called before fit or if inputs invalid.
        """
        if self.theta_ is None or self.var_ is None or self.class_prior_ is None:
            raise ValueError("Model is not fitted. Call fit(X, y) before predict(X).")
        Xc = self._validate_X(X)

        log_probs = self._joint_log_likelihood(Xc)
        idx = np.argmax(log_probs, axis=1)
        return self.classes_[idx]

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """
        Compute joint log likelihood log P(y=c) + sum_j log P(x_j | y=c).

        Algorithm:
        - Use Gaussian log-density with precomputed means/variances.

        Args:
            X: numpy.ndarray, shape (n_samples, n_features).

        Returns:
            log_l: numpy.ndarray, shape (n_samples, n_classes).
        """
        # Gaussian log-density per feature: -0.5*log(2pi*var) - (x-mean)^2/(2*var)
        n_samples = X.shape[0]
        n_classes = self.classes_.shape[0]
        log_l = np.empty((n_samples, n_classes), dtype=np.float64)
        const = -0.5 * np.log(2.0 * np.pi)
        for i in range(n_classes):
            mean_i = self.theta_[i]
            var_i = self.var_[i]
            log_prior_i = np.log(self.class_prior_[i])
            # Broadcast computations across samples/features
            log_likelihood = const - 0.5 * np.log(var_i) - ((X - mean_i) ** 2) / (2.0 * var_i)
            # Sum over features, add log prior
            log_l[:, i] = log_prior_i + np.sum(log_likelihood, axis=1)
        return log_l

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        """
        Ensure X is a 2D numpy array with numeric dtype; return float64 copy.

        Algorithm:
        - Type/shape checks; cast to float64.

        Args:
            X: numpy.ndarray, shape (n_samples, n_features)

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


if __name__ == "__main__":
    # Demo: Weather-based Activity Prediction
    # Features: [temperature_celsius, humidity_percent]
    # Activities: Indoor, Outdoor, Water

    # Training data
    X_train = np.array([
        # Indoor activities (cold/rainy weather): temp 10-20°C, humidity 60-90%
        [15, 75], [12, 80], [18, 70], [14, 85], [16, 65], [13, 78],
        [17, 82], [11, 88], [19, 72], [15, 80],
        # Outdoor activities (pleasant weather): temp 20-28°C, humidity 30-50%
        [24, 40], [22, 35], [26, 45], [23, 38], [25, 42], [21, 48],
        [27, 36], [24, 44], [22, 40], [26, 38],
        # Water activities (hot/humid weather): temp 28-38°C, humidity 50-80%
        [32, 65], [30, 70], [35, 60], [33, 68], [31, 75], [34, 62],
        [36, 72], [29, 66], [37, 58], [32, 70],
    ], dtype=np.float64)

    y_train = np.array(
        ['Indoor'] * 10 +
        ['Outdoor'] * 10 +
        ['Water'] * 10
    )

    gnb = GaussianNaiveBayes(var_smoothing=1e-2)
    gnb.fit(X_train, y_train)

    # Test cases
    X_test = np.array([
        [16, 78],   # Should predict Indoor
        [25, 42],   # Should predict Outdoor
        [33, 68],   # Should predict Water
        [20, 55],   # Boundary case
    ], dtype=np.float64)

    preds = gnb.predict(X_test)

    print("Demo: Weather-based Activity Prediction (Naive Bayes)")
    print("Features: [temperature_celsius, humidity_percent]\n")
    print("Test Cases:")
    for features, pred in zip(X_test, preds):
        print(f"  Temp: {features[0]}°C, Humidity: {features[1]}% -> {pred}")


