import argparse
import re
from urllib.request import urlopen


MODELS = ("simple_adder", "tiny_cv_classifier")
COUNTER_NAME = "custom_inference_processing_seconds_total"
GAUGE_NAME = "custom_inflight_requests"
REQUIRED_PATTERNS = [
    f"# HELP {COUNTER_NAME}",
    f"# TYPE {COUNTER_NAME} counter",
    f"# HELP {GAUGE_NAME}",
    f"# TYPE {GAUGE_NAME} gauge",
    'custom_inference_processing_seconds_total{model="simple_adder",version="1"}',
    'custom_inference_processing_seconds_total{model="tiny_cv_classifier",version="1"}',
    'custom_inflight_requests{model="simple_adder",version="1"}',
    'custom_inflight_requests{model="tiny_cv_classifier",version="1"}',
]


def main() -> None:
    """Проверить наличие и числовые значения пользовательских метрик Triton."""
    parser = argparse.ArgumentParser(description="Проверить кастомные Prometheus-метрики Triton.")
    parser.add_argument("--url", default="http://localhost:8002/metrics", help="Адрес метрик Triton")
    parser.add_argument(
        "--allow-zero-counter",
        action="store_true",
        help="Не требовать положительный COUNTER; полезно до отправки тестовых запросов.",
    )
    parser.add_argument(
        "--allow-active-gauge",
        action="store_true",
        help="Не требовать GAUGE == 0; полезно, если проверка идет прямо во время нагрузки.",
    )
    args = parser.parse_args()

    with urlopen(args.url, timeout=10) as response:
        metrics = response.read().decode("utf-8")

    missing = [pattern for pattern in REQUIRED_PATTERNS if pattern not in metrics]
    if missing:
        raise SystemExit("Не найдены шаблоны метрик:\n" + "\n".join(missing))

    values = _parse_metric_values(metrics)
    errors = []

    for model_name in MODELS:
        counter_value = values.get((COUNTER_NAME, model_name))
        gauge_value = values.get((GAUGE_NAME, model_name))

        if counter_value is None:
            errors.append(f"не найдено числовое значение COUNTER для {model_name}")
        elif not args.allow_zero_counter and counter_value <= 0:
            errors.append(f"COUNTER для {model_name} должен быть > 0 после тестовых запросов, получено {counter_value}")

        if gauge_value is None:
            errors.append(f"не найдено числовое значение GAUGE для {model_name}")
        elif gauge_value < 0:
            errors.append(f"GAUGE для {model_name} не должен быть отрицательным, получено {gauge_value}")
        elif not args.allow_active_gauge and gauge_value != 0:
            errors.append(f"GAUGE для {model_name} в покое должен быть 0, получено {gauge_value}")

    if errors:
        raise SystemExit("Некорректные значения метрик:\n" + "\n".join(errors))

    print("кастомные метрики: проверка пройдена")
    for pattern in REQUIRED_PATTERNS:
        print(f"найдено: {pattern}")
    for model_name in MODELS:
        print(f"{COUNTER_NAME}{{model=\"{model_name}\"}} = {values[(COUNTER_NAME, model_name)]}")
        print(f"{GAUGE_NAME}{{model=\"{model_name}\"}} = {values[(GAUGE_NAME, model_name)]}")


def _parse_metric_values(metrics: str) -> dict[tuple[str, str], float]:
    """Извлечь значения пользовательских метрик из Prometheus-текста."""
    values = {}
    metric_re = re.compile(
        rf"^({COUNTER_NAME}|{GAUGE_NAME})"
        r'\{[^}]*model="([^"]+)"[^}]*version="1"[^}]*\}\s+([-+0-9.eE]+)$'
    )

    for line in metrics.splitlines():
        match = metric_re.match(line)
        if not match:
            continue
        metric_name, model_name, raw_value = match.groups()
        values[(metric_name, model_name)] = float(raw_value)

    return values


if __name__ == "__main__":
    main()
