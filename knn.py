import numpy as np
from typing import Literal, Optional


class KNearestNeighbors:
    """
    k-Nearest Neighbors (kNN) for classification and regression using only numpy.

    Algorithm (predict for one query):
    1) Compute distances from the query to all training samples (Euclidean).
    2) Select indices of the k smallest distances.
    3a) Classification: return the most frequent class among neighbors (deterministic tie-breaker).
    3b) Regression: return the mean of neighbor targets.

    Notes:
    - Only Euclidean distance is supported to keep the implementation crisp.
    - Inputs must be numpy arrays; we fail fast on unsupported types.
    - For classification, class labels are encoded internally but original labels are returned.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        mode: Literal["classification", "regression"] = "classification",
    ) -> None:
        """
        Initialize the estimator.

        Algorithm summary: only parameter setup and validation.

        Args:
            n_neighbors: Number of neighbors k (k >= 1).
            mode: "classification" or "regression".

        Raises:
            ValueError: If arguments are invalid.
        """
        if not isinstance(n_neighbors, int) or n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        if mode not in ("classification", "regression"):
            raise ValueError('mode must be "classification" or "regression"')
        self.n_neighbors = int(n_neighbors)
        self.mode = mode

        # Learned attributes after fit
        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None  # for classification

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNearestNeighbors":
        """
        Store training data.

        Algorithm:
        - Validate X and y; cast to float64 (X) and appropriate dtype (y).
        - For classification, store sorted unique class labels and encode y to 0..C-1.

        Args:
            X: 2D numpy array, shape (n_samples, n_features). Numeric.
            y: 1D numpy array, shape (n_samples,). For classification, labels can be ints or
               strings castable to a stable representation; for regression, must be numeric.

        Returns:
            self

        Raises:
            TypeError/ValueError: If inputs are invalid or shapes mismatch.
        """
        # Validate inputs
        X = self._validate_X(X)
        if not isinstance(y, np.ndarray):
            raise TypeError("y must be a numpy.ndarray")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y must be 1D and have the same number of samples as X")

        if self.mode == "classification":
            # Encode class labels to integer indices 0..C-1
            classes = np.unique(y)
            self.classes_ = classes
            # Map each label to index
            label_to_index = {label: i for i, label in enumerate(classes)}
            y_encoded = np.array([label_to_index[label] for label in y], dtype=np.int64)
            self._y = y_encoded
        else:
            # Regression targets must be numeric
            if not np.issubdtype(y.dtype, np.number):
                raise TypeError("For regression mode, y must be numeric")
            self._y = y.astype(np.float64, copy=True)

        self._X = X
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels/values for samples in `X` using stored training data.

        Algorithm:
        - Validate that the model is fitted and validate `X`.
        - Compute pairwise squared Euclidean distances to training samples.
        - Use argpartition to select k nearest neighbors for each query efficiently.
        - Classification: majority vote (ties resolved by smallest class index).
        - Regression: mean of neighbor targets.

        Args:
            X: 2D numpy array, shape (n_query, n_features).

        Returns:
            preds: 1D numpy array of predictions (class labels or floats).

        Raises:
            ValueError: If called before `fit` or if k > n_train.
        """
        if self._X is None or self._y is None:
            raise ValueError("Model is not fitted. Call fit(X, y) before predict(X).")
        Xq = self._validate_X(X)
        n_train = self._X.shape[0]
        if self.n_neighbors > n_train:
            raise ValueError("n_neighbors cannot exceed number of training samples")

        # Compute squared distances between queries and training points
        dists2 = self._squared_euclidean_distances(Xq, self._X)

        # Indices of k nearest neighbors for each query
        knn_idx = np.argpartition(dists2, kth=self.n_neighbors - 1, axis=1)[:, : self.n_neighbors]

        if self.mode == "classification":
            y_neighbors = self._y[knn_idx]
            # Majority vote per row; ties broken by smallest class index via argmax behavior
            num_queries = y_neighbors.shape[0]
            preds_idx = np.empty(num_queries, dtype=np.int64)
            for i in range(num_queries):
                counts = np.bincount(y_neighbors[i], minlength=int(self.classes_.shape[0]))
                preds_idx[i] = int(np.argmax(counts))
            # Map indices back to original class labels
            return self.classes_[preds_idx]

        # Regression: mean of neighbor targets
        y_neighbors = self._y[knn_idx]
        return np.mean(y_neighbors, axis=1)

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        """
        Ensure `X` is a 2D numpy array of numeric type; return float64 copy.

        Algorithm:
        - Type check, shape check, cast to float64.

        Args:
            X: numpy.ndarray of shape (n_samples, n_features). Numeric dtype.

        Returns:
            Xc: float64 copy of X.

        Raises:
            TypeError/ValueError: On invalid inputs.
        """
        if not isinstance(X, np.ndarray):
            raise TypeError("X must be a numpy.ndarray")
        if X.ndim != 2:
            raise ValueError("X must be 2D with shape (n_samples, n_features)")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must have at least one sample and one feature")
        return X.astype(np.float64, copy=True)

    @staticmethod
    def _squared_euclidean_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Compute pairwise squared Euclidean distances between rows of A and rows of B.

        Algorithm:
        - Use broadcasting to avoid explicit Python loops; omit sqrt for efficiency since
          ranking is preserved.

        Args:
            A: numpy.ndarray, shape (n_A, n_features).
            B: numpy.ndarray, shape (n_B, n_features).

        Returns:
            D2: numpy.ndarray, shape (n_A, n_B) of squared distances.

        Raises:
            ValueError: If feature dimensions mismatch.
        """
        if A.shape[1] != B.shape[1]:
            raise ValueError("A and B must have the same number of features")
        # Compute squared distances efficiently with broadcasting
        diff = A[:, None, :] - B[None, :, :]
        return np.sum(diff * diff, axis=2)


if __name__ == "__main__":
    # Demo: Fruit classification based on weight (grams) and sweetness (scale 1-10)
    # Apple: weight 150-200g, sweetness 5-7
    # Orange: weight 130-180g, sweetness 6-8
    # Banana: weight 100-150g, sweetness 7-9

    # Training data: [weight_grams, sweetness_score]
    X_train = np.array([
        # Apples
        [180, 6], [175, 5], [190, 6], [165, 7], [185, 5], [170, 6],
        # Oranges
        [150, 7], [160, 8], [145, 6], [170, 7], [155, 8], [140, 7],
        # Bananas
        [120, 8], [130, 9], [110, 7], [125, 8], [135, 9], [115, 8],
    ], dtype=np.float64)

    y_train = np.array(
        ['Apple'] * 6 +
        ['Orange'] * 6 +
        ['Banana'] * 6
    )

    knn = KNearestNeighbors(n_neighbors=3, mode="classification")
    knn.fit(X_train, y_train)

    # Test cases: new fruits to classify
    X_test = np.array([
        [175, 6],   # Should be Apple
        [155, 7],   # Should be Orange
        [120, 8],   # Should be Banana
        [165, 7],   # Ambiguous - could be Apple or Orange
    ], dtype=np.float64)

    preds = knn.predict(X_test)

    print("Demo: Fruit Classification (KNN)")
    print("Features: [weight_grams, sweetness_score]\n")
    print("Test Cases:")
    for features, pred in zip(X_test, preds):
        print(f"  {features} -> {pred}")


