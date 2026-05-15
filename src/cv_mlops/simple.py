import numpy as np


def add_arrays(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Сложить два массива и вернуть совместимый с Triton результат float32."""
    return np.asarray(a + b, dtype=np.float32)
