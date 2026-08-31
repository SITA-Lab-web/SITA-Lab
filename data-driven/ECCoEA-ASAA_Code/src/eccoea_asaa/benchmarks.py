"""Benchmark functions used by the main-paper experiments (F1-F10)."""

from pathlib import Path

import numpy as np


DATA_DIR = Path(__file__).with_name("data") / "legacy"
ROTATION_MODE = "fixed"
_ROTATION_CACHE: dict[tuple[int, float], np.ndarray] = {}
_SCHWEFEL_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def configure_benchmarks(*, rotation_mode: str = "fixed") -> None:
    """Select fixed or legacy rotation behavior and reset local caches."""
    if rotation_mode not in {"fixed", "legacy"}:
        raise ValueError("rotation_mode must be 'fixed' or 'legacy'")
    global ROTATION_MODE
    ROTATION_MODE = rotation_mode
    _ROTATION_CACHE.clear()
    _SCHWEFEL_CACHE.clear()


def sphere(x: np.ndarray) -> np.ndarray:
    return np.sum(np.square(x), axis=x.ndim - 1)


def step(x: np.ndarray) -> np.ndarray:
    rounded = np.floor(x + 0.5)
    return np.sum(np.square(rounded), axis=x.ndim - 1)


def ellipsoid(x: np.ndarray) -> np.ndarray:
    weights = np.arange(1, x.shape[-1] + 1)
    return np.matmul(np.square(x), weights)


def rosenbrock(x: np.ndarray) -> np.ndarray:
    terms = 100 * np.square(np.square(x[..., :-1]) - x[..., 1:])
    terms += np.square(x[..., 1:])
    return np.sum(terms, axis=x.ndim - 1)


def rastrigin(x: np.ndarray) -> np.ndarray:
    terms = np.square(x) - 10 * np.cos(2 * np.pi * x) + 10
    return np.sum(terms, axis=x.ndim - 1)


def ackley(x: np.ndarray) -> np.ndarray:
    dimension = x.shape[-1]
    square_mean = np.sqrt(np.sum(np.square(x), axis=x.ndim - 1) / dimension)
    cosine_mean = np.sum(np.cos(2 * np.pi * x), axis=x.ndim - 1) / dimension
    return -20 * np.exp(-0.2 * square_mean) - np.exp(cosine_mean) + 20 + np.e


def griewank(x: np.ndarray) -> np.ndarray:
    dimension = x.shape[-1]
    sum_term = np.sum(np.square(x), axis=x.ndim - 1) / 4000
    divisors = np.sqrt(np.arange(1, dimension + 1))
    product_term = np.prod(np.cos(x / divisors), axis=x.ndim - 1)
    return 1 + sum_term - product_term


def _load_vector(name: str, dimension: int) -> np.ndarray:
    values = np.loadtxt(DATA_DIR / name)
    if values.shape[0] < dimension:
        raise ValueError(f"{name} does not support dimension {dimension}")
    return values[:dimension]


def shifted_rastrigin(x: np.ndarray) -> np.ndarray:
    offset = _load_vector("rastrigin_func_data.dat", x.shape[-1])
    return rastrigin(x - offset) - 330


def shifted_sphere(x: np.ndarray) -> np.ndarray:
    offset = _load_vector("sphere_func_data.dat", x.shape[-1]) / 8
    return sphere(x - offset)


def shifted_step(x: np.ndarray) -> np.ndarray:
    offset = _load_vector("step_func_data.dat", x.shape[-1]) / 8
    return step(x - offset)


def _legacy_gram_schmidt(matrix: np.ndarray) -> np.ndarray:
    result = matrix.copy()
    for column in range(result.shape[1]):
        for previous in range(column):
            projection = np.dot(result[:, column], result[:, previous])
            result[:, column] -= projection * result[:, previous]
        norm = np.linalg.norm(result[:, column])
        if norm == 0:
            return _legacy_gram_schmidt(np.random.randn(*matrix.shape))
        result[:, column] /= norm
    return result


def _legacy_random_rotation(dimension: int, condition: float) -> np.ndarray:
    left = _legacy_gram_schmidt(np.random.randn(dimension, dimension))
    right = _legacy_gram_schmidt(np.random.randn(dimension, dimension))
    samples = np.random.rand(dimension)
    span = np.max(samples) - np.min(samples)
    exponents = np.zeros(dimension) if span == 0 else (samples - np.min(samples)) / span
    scales = np.diag(np.power(condition, exponents))
    return left @ scales @ right


def _random_rotation(dimension: int, condition: float) -> np.ndarray:
    """Generate a numerically stable, fixed-per-run rotation matrix."""
    left, _ = np.linalg.qr(np.random.randn(dimension, dimension))
    right, _ = np.linalg.qr(np.random.randn(dimension, dimension))
    scales = np.geomspace(1.0, condition, num=dimension)
    return np.einsum("ij,j,jk->ik", left, scales, right)


def _rotation_matrix(dimension: int, condition: float) -> np.ndarray:
    filename = DATA_DIR / f"rastrigin_M_D{dimension}.dat"
    if filename.exists():
        return np.loadtxt(filename)
    if ROTATION_MODE == "legacy":
        return _legacy_random_rotation(dimension, condition)
    key = (dimension, condition)
    if key not in _ROTATION_CACHE:
        _ROTATION_CACHE[key] = _random_rotation(dimension, condition)
    return _ROTATION_CACHE[key]


def shifted_rotated_rastrigin(x: np.ndarray) -> np.ndarray:
    dimension = x.shape[-1]
    offset = _load_vector("rastrigin_func_data.dat", dimension)
    matrix = _rotation_matrix(dimension, condition=2)
    return rastrigin((x - offset) @ matrix) - 330


def weierstrass(x: np.ndarray) -> np.ndarray:
    shifted = x + 0.5
    a, b, maximum_k = 0.5, 3, 20
    total = np.zeros_like(shifted)
    constant = 0.0
    for k in range(maximum_k):
        total += a**k * np.cos(2 * np.pi * b**k * shifted)
        constant += a**k * np.cos(2 * np.pi * b**k * 0.5)
    return np.sum(total, axis=x.ndim - 1) - x.shape[-1] * constant


def shifted_rotated_weierstrass(x: np.ndarray) -> np.ndarray:
    dimension = x.shape[-1]
    offset = _load_vector("weierstrass_func_data.dat", dimension)
    filename = DATA_DIR / f"weierstrass_M_D{dimension}.dat"
    if filename.exists():
        matrix = np.loadtxt(filename)
    elif ROTATION_MODE == "legacy":
        matrix = _legacy_random_rotation(dimension, condition=2)
    else:
        key = (dimension, 2.0)
        if key not in _ROTATION_CACHE:
            _ROTATION_CACHE[key] = _random_rotation(dimension, condition=2)
        matrix = _ROTATION_CACHE[key]
    return weierstrass((x - offset) @ matrix) + 90


def _schwefel_parameters(
    dimension: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = np.load(DATA_DIR / "schwefel_func_alpha.npz")
    if source["Alpha"].shape[0] >= dimension:
        return (
            source["Alpha"][:dimension],
            source["A"][:dimension, :dimension],
            source["B"][:dimension, :dimension],
        )
    if dimension not in _SCHWEFEL_CACHE:
        alpha = np.random.uniform(-np.pi, np.pi, size=dimension)
        matrix_a = np.random.randint(-100, 100, size=(dimension, dimension))
        matrix_b = np.random.randint(-100, 100, size=(dimension, dimension))
        _SCHWEFEL_CACHE[dimension] = (alpha, matrix_a, matrix_b)
    return _SCHWEFEL_CACHE[dimension]


def schwefel(x: np.ndarray) -> np.ndarray:
    dimension = x.shape[-1]
    alpha, matrix_a, matrix_b = _schwefel_parameters(dimension)
    target = np.sum(matrix_a * np.sin(alpha) + matrix_b * np.cos(alpha), axis=1)
    if x.ndim == 1:
        prediction = np.sum(matrix_a * np.sin(x) + matrix_b * np.cos(x), axis=1)
        return np.sum(np.square(target - prediction)) - 460
    result = np.zeros(x.shape[0])
    for index, row in enumerate(x):
        prediction = np.sum(matrix_a * np.sin(row) + matrix_b * np.cos(row), axis=1)
        result[index] = np.sum(np.square(target - prediction)) - 460
    return result
