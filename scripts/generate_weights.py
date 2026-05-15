from pathlib import Path

from cv_mlops.tiny_cv import generate_tiny_weights, save_weights


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = ROOT / "model_repository" / "tiny_cv_classifier" / "1" / "weights.npz"


def main() -> None:
    """Сгенерировать и сохранить случайные веса CV-модели."""
    save_weights(WEIGHTS_PATH, generate_tiny_weights(seed=7))
    size_kib = WEIGHTS_PATH.stat().st_size / 1024
    print(f"Записан файл весов {WEIGHTS_PATH} ({size_kib:.1f} КиБ)")


if __name__ == "__main__":
    main()
