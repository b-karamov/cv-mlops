import argparse

import numpy as np
import tritonclient.http as httpclient


def make_images() -> np.ndarray:
    """Создать небольшой батч синтетических изображений для проверки CV-модели."""
    images = np.zeros((4, 3, 32, 32), dtype=np.float32)
    images[0, :, 4:28, 4:28] = 0.25
    images[1, 0, 8:24, 8:24] = 1.0
    images[2, 1, :, 12:20] = 0.8
    images[3, 2, 12:20, :] = 0.8
    return images


def infer(url: str) -> None:
    """Отправить синтетические изображения в CV-модель и проверить ответ."""
    client = httpclient.InferenceServerClient(url=url)
    images = make_images()
    image_input = httpclient.InferInput("IMAGE", images.shape, "FP32")
    image_input.set_data_from_numpy(images)

    response = client.infer(
        "tiny_cv_classifier",
        inputs=[image_input],
        outputs=[
            httpclient.InferRequestedOutput("PROBS"),
            httpclient.InferRequestedOutput("CLASS_ID"),
        ],
    )
    probs = response.as_numpy("PROBS")
    class_ids = response.as_numpy("CLASS_ID")

    np.testing.assert_allclose(probs.sum(axis=1), np.ones(images.shape[0], dtype=np.float32), rtol=1e-5)
    assert class_ids.shape == (images.shape[0], 1)

    print("tiny_cv_classifier: проверка пройдена")
    for idx, (class_id, sample_probs) in enumerate(zip(class_ids[:, 0], probs, strict=True)):
        confidence = float(sample_probs[class_id])
        print(f"пример={idx} class_id={int(class_id)} уверенность={confidence:.4f}")


def main() -> None:
    """Разобрать аргументы командной строки и запустить проверочный CV-запрос."""
    parser = argparse.ArgumentParser(description="Отправить синтетические изображения в Triton tiny_cv_classifier.")
    parser.add_argument("--url", default="localhost:8000", help="HTTP-адрес Triton")
    args = parser.parse_args()
    infer(args.url)


if __name__ == "__main__":
    main()
