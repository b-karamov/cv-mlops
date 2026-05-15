import argparse

import numpy as np
import tritonclient.http as httpclient


def infer(url: str) -> None:
    """Отправить тестовый батч в модель сложения и проверить ответ."""
    client = httpclient.InferenceServerClient(url=url)
    a = np.array([[1.0], [2.5], [-4.0], [100.0]], dtype=np.float32)
    b = np.array([[3.0], [-0.5], [10.0], [-1.25]], dtype=np.float32)

    inputs = [
        httpclient.InferInput("A", a.shape, "FP32"),
        httpclient.InferInput("B", b.shape, "FP32"),
    ]
    inputs[0].set_data_from_numpy(a)
    inputs[1].set_data_from_numpy(b)
    outputs = [httpclient.InferRequestedOutput("SUM")]

    response = client.infer("simple_adder", inputs=inputs, outputs=outputs)
    result = response.as_numpy("SUM")
    expected = a + b
    np.testing.assert_allclose(result, expected, rtol=1e-6)

    print("simple_adder: проверка пройдена")
    for left, right, actual in zip(a[:, 0], b[:, 0], result[:, 0], strict=True):
        print(f"{left:.2f} + {right:.2f} = {actual:.2f}")


def main() -> None:
    """Разобрать аргументы командной строки и запустить проверочный запрос."""
    parser = argparse.ArgumentParser(description="Отправить тестовые запросы в Triton simple_adder.")
    parser.add_argument("--url", default="localhost:8000", help="HTTP-адрес Triton")
    args = parser.parse_args()
    infer(args.url)


if __name__ == "__main__":
    main()
