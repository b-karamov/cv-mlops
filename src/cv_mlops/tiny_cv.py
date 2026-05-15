from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TinyCVWeights:
    """Контейнер весов малой CV-модели."""

    conv: np.ndarray
    bias: np.ndarray
    dense: np.ndarray
    dense_bias: np.ndarray


def generate_tiny_weights(seed: int = 7) -> TinyCVWeights:
    """Создать детерминированные малые веса для учебной CV-модели."""
    rng = np.random.default_rng(seed)
    conv = rng.normal(0.0, 0.18, size=(8, 3, 3, 3)).astype(np.float32)
    bias = rng.normal(0.0, 0.05, size=(8,)).astype(np.float32)
    dense = rng.normal(0.0, 0.25, size=(8, 10)).astype(np.float32)
    dense_bias = rng.normal(0.0, 0.05, size=(10,)).astype(np.float32)
    return TinyCVWeights(conv=conv, bias=bias, dense=dense, dense_bias=dense_bias)


def save_weights(path: str | Path, weights: TinyCVWeights) -> None:
    """Сохранить веса модели в сжатый NumPy-архив."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        conv=weights.conv,
        bias=weights.bias,
        dense=weights.dense,
        dense_bias=weights.dense_bias,
    )


def load_weights(path: str | Path) -> TinyCVWeights:
    """Загрузить веса модели из NumPy-архива."""
    with np.load(path) as data:
        return TinyCVWeights(
            conv=data["conv"].astype(np.float32),
            bias=data["bias"].astype(np.float32),
            dense=data["dense"].astype(np.float32),
            dense_bias=data["dense_bias"].astype(np.float32),
        )


def version_directory_from_triton_args(args: dict[str, str]) -> Path:
    """Получить директорию версии модели из аргументов Triton Python backend."""
    return Path(args["model_repository"]) / args["model_version"]


class TinyCVClassifier:
    """Малый детерминированный классификатор изображений для практики с Triton."""

    def __init__(self, weights: TinyCVWeights):
        """Инициализировать классификатор готовыми весами."""
        self.weights = weights

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Выполнить инференс для батча изображений."""
        images = self._prepare_images(images)
        features = self._extract_features(images)
        logits = features @ self.weights.dense + self.weights.dense_bias
        probs = self._softmax(logits)
        class_ids = np.argmax(probs, axis=1, keepdims=True).astype(np.int64)
        return probs.astype(np.float32), class_ids

    def _prepare_images(self, images: np.ndarray) -> np.ndarray:
        """Проверить форму входа и привести значения пикселей к диапазону [0, 1]."""
        images = np.asarray(images, dtype=np.float32)
        if images.ndim != 4 or images.shape[1:] != (3, 32, 32):
            raise ValueError(f"ожидалась форма IMAGE [batch, 3, 32, 32], получено {images.shape}")
        if images.max(initial=0.0) > 1.5:
            images = images / 255.0
        return np.clip(images, 0.0, 1.0)

    def _extract_features(self, images: np.ndarray) -> np.ndarray:
        """Извлечь признаки с помощью малой сверточной части модели."""
        padded = np.pad(images, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
        batch = images.shape[0]
        out = np.empty((batch, 8, 32, 32), dtype=np.float32)

        for channel in range(8):
            response = np.zeros((batch, 32, 32), dtype=np.float32)
            for in_channel in range(3):
                kernel = self.weights.conv[channel, in_channel]
                for row in range(3):
                    for col in range(3):
                        response += kernel[row, col] * padded[:, in_channel, row : row + 32, col : col + 32]
            out[:, channel] = np.maximum(response + self.weights.bias[channel], 0.0)

        return out.mean(axis=(2, 3))

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        """Преобразовать логиты в вероятности классов."""
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted, dtype=np.float32)
        return exp / exp.sum(axis=1, keepdims=True)
