import numpy as np
from typing import Optional


class KMeans:
    """
    K-Means clustering using only numpy.

    Algorithm (Lloyd's algorithm):
    1) Initialize `k` centroids by sampling points from the dataset without replacement.
    2) Repeat until convergence or `max_iter`:
       - Assign each sample to the nearest centroid using Euclidean distance.
       - Update each centroid as the mean of points assigned to it.
       - Stop early if the maximum centroid shift is <= `tol`.

    Notes:
    - Fails fast if an empty cluster occurs (no points assigned to a centroid) to avoid
      silent fallbacks. Choose another `random_state` or adjust `k`.
    - Inputs must be numpy arrays; lists/pandas objects are not accepted to keep
      assumptions explicit and predictable during development.
    """

    def __init__(
        self,
        n_clusters: int,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
    ) -> None:
        """
        Initialize the estimator.

        Algorithm summary: only parameter setup and validation.

        Args:
            n_clusters: Number of clusters k (k >= 1).
            max_iter: Maximum number of iterations to run the refinement loop.
            tol: Convergence threshold on the maximum centroid shift (L2 norm).
            random_state: Optional seed for reproducible centroid initialization.

        Raises:
            ValueError: If any argument is invalid (e.g., n_clusters < 1, tol <= 0, max_iter < 1).
        """
        if not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer")
        if not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not (isinstance(tol, float) or isinstance(tol, int)) or tol <= 0:
            raise ValueError("tol must be a positive float")

        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state

        # Learned attributes 
        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: Optional[float] = None

    def fit(self, X: np.ndarray) -> "KMeans":
        """
        Fit the K-Means model on data `X`.

        Algorithm:
        - Validate `X` shape and dtype, convert to float64.
        - Initialize `k` centroids by sampling from `X`.
        - Iterate: assign labels by nearest centroid; recompute centroids; check shift.
        - Stop when converged or reach `max_iter`.

        Args:
            X: 2D numpy array with shape (n_samples, n_features). dtype numeric.

        Returns:
            self: The fitted estimator with attributes `cluster_centers_`, `labels_`, `inertia_`.

        Raises:
            TypeError: If `X` is not a numpy array.
            ValueError: If `X` is not 2D or has fewer samples than `n_clusters`.
            ValueError: If an empty cluster occurs during fitting.
        """
        # Validate input matrix
        X = self._validate_X(X)
        num_samples, _ = X.shape
        if num_samples < self.n_clusters:
            raise ValueError("Number of samples must be >= n_clusters")

        rng = np.random.default_rng(self.random_state)
        init_indices = rng.choice(num_samples, size=self.n_clusters, replace=False)
        centers = X[init_indices].copy()

        for _ in range(self.max_iter):
            # Compute distances between points and current centers
            distances = self._euclidean_distances(X, centers)

            labels = np.argmin(distances, axis=1)

            new_centers = np.zeros_like(centers)
            for k in range(self.n_clusters):
                members = X[labels == k]
                if members.shape[0] == 0:
                    raise ValueError(
                        "Empty cluster encountered during fit; try a different random_state or k"
                    )
                new_centers[k] = members.mean(axis=0)

            # Compute max shift using manual L2 norm calculation
            shifts = new_centers - centers
            center_shift = float(np.sqrt(np.sum(shifts * shifts, axis=1)).max())
            centers = new_centers
            if center_shift <= self.tol:
                break

        # Compute final distances and assignments for reporting
        final_distances = self._euclidean_distances(X, centers)
        final_labels = np.argmin(final_distances, axis=1)
        inertia = float(np.sum((X - centers[final_labels]) ** 2))

        self.cluster_centers_ = centers
        self.labels_ = final_labels
        self.inertia_ = inertia
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Assign each sample in `X` to the nearest learned centroid.

        Algorithm:
        - Validate that the model is fitted.
        - Validate `X` and compute distances to `cluster_centers_`.
        - Return argmin indices as labels.

        Args:
            X: 2D numpy array with shape (n_samples, n_features).

        Returns:
            labels: 1D numpy array of length n_samples with cluster indices in [0, k-1].

        Raises:
            ValueError: If called before `fit`.
            TypeError/ValueError: If `X` validation fails.
        """
        if self.cluster_centers_ is None:
            raise ValueError("Model is not fitted. Call fit(X) before predict(X).")

        X = self._validate_X(X)
        # Compute distances from samples to learned centers
        distances = self._euclidean_distances(X, self.cluster_centers_)
        return np.argmin(distances, axis=1)

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        """
        Ensure `X` is a 2D numpy array of numeric type; return float64 copy.

        Algorithm:
        - Check instance type and dimensionality, cast to float64 for stable linear algebra.

        Args:
            X: Input feature matrix. Expected schema: numpy.ndarray of shape (n_samples, n_features),
               numeric dtype. Lists/pandas objects are not accepted.

        Returns:
            Xc: Copy of X as float64, shape (n_samples, n_features).

        Raises:
            TypeError: If X is not a numpy ndarray.
            ValueError: If X is not 2D or is empty.
        """
        if not isinstance(X, np.ndarray):
            raise TypeError("X must be a numpy.ndarray")
        if X.ndim != 2:
            raise ValueError("X must be 2D with shape (n_samples, n_features)")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must have at least one sample and one feature")
        return X.astype(np.float64, copy=True)

    @staticmethod
    def _euclidean_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Compute pairwise Euclidean distances between rows of A and rows of B.

        Algorithm:
        - Use broadcasting to form (n_A, n_B, n_features) differences and reduce along features.

        Args:
            A: numpy.ndarray, shape (n_A, n_features)
            B: numpy.ndarray, shape (n_B, n_features)

        Returns:
            D: numpy.ndarray, shape (n_A, n_B) with distances.

        Raises:
            ValueError: If A and B have incompatible feature dimensions.
        """
        if A.shape[1] != B.shape[1]:
            raise ValueError("A and B must have the same number of features")
        # Compute pairwise distances efficiently with broadcasting
        diff = A[:, None, :] - B[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))


if __name__ == "__main__":
    # Demo: cluster data generated from 3 true centroids with Gaussian noise
    rng = np.random.default_rng(42)

    # Define 3 true centroids
    true_centroids = np.array([
        [2.0, 3.0],
        [8.0, 5.0],
        [5.0, 10.0]
    ])

    # Generate data around each centroid with Gaussian noise
    n_per_cluster = 60
    clusters = []
    for centroid in true_centroids:
        # Add Gaussian noise around each centroid
        cluster_data = centroid + rng.normal(0.0, 0.8, size=(n_per_cluster, 2))
        clusters.append(cluster_data)

    X_demo = np.vstack(clusters)

    # Run KMeans to recover the centroids
    model = KMeans(n_clusters=3, max_iter=100, tol=1e-4, random_state=7)
    model.fit(X_demo)

    print("True centroids:")
    print(true_centroids)
    print("\nLearned cluster centers:")
    print(model.cluster_centers_)
    print("\nInertia:", model.inertia_)

    # Show predictions for first 5 samples from each cluster
    print("\nFirst 5 samples from cluster 0, predicted labels:", model.predict(X_demo[:5]))
    print("First 5 samples from cluster 1, predicted labels:", model.predict(X_demo[60:65]))
    print("First 5 samples from cluster 2, predicted labels:", model.predict(X_demo[120:125]))


