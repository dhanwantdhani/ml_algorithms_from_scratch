import numpy as np
from typing import Tuple


def make_triangle_clusters(n_per_cluster: int, noise_std: float, seed: int) -> np.ndarray:
    """
    Generate 2D data with three cluster centroids arranged as an approximate triangle.

    Algorithm:
    - Place three centroids at fixed coordinates forming a triangle.
    - For each centroid, sample `n_per_cluster` points by adding Gaussian noise
      with standard deviation `noise_std` (deterministic via `seed`).
    - Concatenate all cluster points into a single array.

    Args:
        n_per_cluster: Number of points per centroid (>= 1).
        noise_std: Standard deviation of the Gaussian jitter around each centroid (> 0).
        seed: Integer seed for deterministic generation.

    Returns:
        X: numpy.ndarray of shape (3*n_per_cluster, 2), float64.
    """
    if n_per_cluster < 1:
        raise ValueError("n_per_cluster must be >= 1")
    if noise_std <= 0:
        raise ValueError("noise_std must be > 0")

    rng = np.random.default_rng(seed)
    # Approximate equilateral triangle centroids
    centroids = np.array([[0.0, 0.0], [3.0, 0.0], [1.5, 2.598]])
    clusters = []
    for c in centroids:
        pts = c + rng.normal(0.0, noise_std, size=(n_per_cluster, 2))
        clusters.append(pts)
    X = np.vstack(clusters).astype(np.float64)
    return X


def make_linear_regression_data(
    n_samples: int,
    weights: np.ndarray,
    bias: float,
    noise_std: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a deterministic linear regression dataset y = X @ weights + bias + noise.

    Algorithm:
    - Build a feature matrix X with shape (n_samples, d) where d = len(weights).
      Column 0 is linspace(-2, 2, n_samples). Column 1 (if present) is the reversed
      linspace. Columns >=2 use increasing powers of the base linspace (t^2, t^3, ...).
    - Compute noiseless target y0 = X @ weights + bias.
    - Add small Gaussian noise with std `noise_std` using `seed`.

    Args:
        n_samples: Number of samples (>= 2).
        weights: numpy.ndarray of shape (d,), linear combination coefficients.
        bias: Scalar bias/intercept term.
        noise_std: Standard deviation of added Gaussian noise (>= 0).
        seed: Integer seed for deterministic generation.

    Returns:
        X: numpy.ndarray of shape (n_samples, d), float64.
        y: numpy.ndarray of shape (n_samples,), float64.
    """
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")
    if not isinstance(weights, np.ndarray) or weights.ndim != 1:
        raise TypeError("weights must be a 1D numpy.ndarray")
    d = weights.shape[0]
    if d < 1:
        raise ValueError("weights dimension must be >= 1")
    if noise_std < 0:
        raise ValueError("noise_std must be >= 0")

    t = np.linspace(-2.0, 2.0, num=n_samples, dtype=np.float64)
    cols = []
    for j in range(d):
        if j == 0:
            cols.append(t)
        elif j == 1:
            cols.append(t[::-1])
        else:
            cols.append(t ** (j + 0))
    X = np.stack(cols, axis=1)
    y0 = X @ weights + float(bias)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_std, size=n_samples)
    y = (y0 + noise).astype(np.float64)
    return X, y


def make_linearly_separable_grid(
    n_per_axis: int, weights: np.ndarray, bias: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a 2D grid with binary labels from a linear decision function.

    Algorithm:
    - Form a uniform grid over [-2, 2] x [-2, 2] with `n_per_axis` points per axis.
    - For each point x, label y = 1 if weights·x + bias >= 0 else 0.

    Args:
        n_per_axis: Number of grid points per axis (>= 2).
        weights: numpy.ndarray of shape (2,), linear boundary coefficients.
        bias: Scalar bias for the boundary.

    Returns:
        X: numpy.ndarray of shape (n_per_axis^2, 2)
        y: numpy.ndarray of shape (n_per_axis^2,), values in {0, 1}
    """
    if n_per_axis < 2:
        raise ValueError("n_per_axis must be >= 2")
    if not isinstance(weights, np.ndarray) or weights.shape != (2,):
        raise ValueError("weights must be a numpy array of shape (2,)")

    grid = np.linspace(-2.0, 2.0, num=n_per_axis, dtype=np.float64)
    X1, X2 = np.meshgrid(grid, grid)
    X = np.column_stack([X1.ravel(), X2.ravel()])
    scores = X @ weights + float(bias)
    y = (scores >= 0.0).astype(np.int64)
    return X, y


def make_class_lattice(
    class_means: np.ndarray, offset_values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a multi-class dataset by placing points on a small lattice around each class mean.

    Algorithm:
    - For each class mean vector m (shape (n_features,)), create a Cartesian product of
      `offset_values` across dimensions to form a lattice. Add each offset vector to m
      to obtain a sample.
    - Concatenate all class samples and return labels 0..(n_classes-1).

    Args:
        class_means: numpy.ndarray of shape (n_classes, n_features).
        offset_values: numpy.ndarray of shape (p,), offsets applied per feature.

    Returns:
        X: numpy.ndarray of shape (n_classes * p^n_features, n_features)
        y: numpy.ndarray of shape (n_classes * p^n_features,), integer class labels
    """
    if not isinstance(class_means, np.ndarray) or class_means.ndim != 2:
        raise TypeError("class_means must be a 2D numpy.ndarray")
    if not isinstance(offset_values, np.ndarray) or offset_values.ndim != 1:
        raise TypeError("offset_values must be a 1D numpy.ndarray")
    n_classes, n_features = class_means.shape
    # Build lattice offsets of shape (num_offsets, n_features)
    meshes = np.meshgrid(*([offset_values] * n_features), indexing="xy")
    offsets = np.stack([m.ravel() for m in meshes], axis=1)
    samples = []
    labels = []
    for i in range(n_classes):
        centered = class_means[i][None, :] + offsets
        samples.append(centered)
        labels.append(np.full(centered.shape[0], i, dtype=np.int64))
    X = np.vstack(samples).astype(np.float64)
    y = np.concatenate(labels)
    return X, y


def make_two_moons(
    n_per_moon: int, radius: float, distance: float, noise_std: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate the classic two-moons dataset deterministically.

    Algorithm:
    - First moon: points along the upper semi-circle of radius `radius` centered at (0, 0).
      Parametric form: (r cos t, r sin t) for t in [0, pi].
    - Second moon: reflect and shift the first moon by (+radius, -distance) and sign flip on y.
      Parametric form: (r - r cos t, -r sin t - distance).
    - Add Gaussian jitter with std `noise_std` using `seed`.

    Args:
        n_per_moon: Points per moon (>= 2).
        radius: Radius of the moons (> 0).
        distance: Vertical offset between moons (>= 0).
        noise_std: Standard deviation of noise (>= 0).
        seed: Integer seed for determinism.

    Returns:
        X: numpy.ndarray of shape (2*n_per_moon, 2)
        y: numpy.ndarray of shape (2*n_per_moon,), labels {0, 1}
    """
    if n_per_moon < 2:
        raise ValueError("n_per_moon must be >= 2")
    if radius <= 0:
        raise ValueError("radius must be > 0")
    if distance < 0:
        raise ValueError("distance must be >= 0")
    if noise_std < 0:
        raise ValueError("noise_std must be >= 0")

    t = np.linspace(0.0, np.pi, num=n_per_moon, dtype=np.float64)
    moon1 = np.column_stack([radius * np.cos(t), radius * np.sin(t)])
    moon2 = np.column_stack([radius - radius * np.cos(t), -radius * np.sin(t) - distance])

    X = np.vstack([moon1, moon2])
    y = np.concatenate([np.zeros(n_per_moon, dtype=np.int64), np.ones(n_per_moon, dtype=np.int64)])

    rng = np.random.default_rng(seed)
    X_noisy = X + rng.normal(0.0, noise_std, size=X.shape)
    return X_noisy.astype(np.float64), y


