# Triton CV MLOps

Учебный репозиторий для запуска двух моделей на Python-backend в NVIDIA Triton Inference Server, проверки инференса по HTTP, пользовательских метрик и измерения производительности через Performance Analyzer / Model Analyzer.

## Что внутри

- `simple_adder` - минимальная проверочная модель, складывает два `FP32` тензора `A` и `B`.
- `tiny_cv_classifier` - легкая NumPy CV-модель для входа `IMAGE` формы `[3, 32, 32]`; веса лежат в `model_repository/tiny_cv_classifier/1/weights.npz` и занимают около 2 KiB.
- Обе модели используют Triton Python backend и публикуют пользовательские Prometheus-метрики:
  - `custom_inference_processing_seconds_total` (`COUNTER`) - суммарное время обработки запросов.
  - `custom_inflight_requests` (`GAUGE`) - текущее количество запросов в обработке.

## Требования

- macOS `26.4.1`, Apple M5.
- Docker Desktop с engine `29.4.0`, платформа контейнеров `linux/arm64`.
- GPU не требуется: модели запускаются на CPU.
- Образы NVIDIA:
  - `nvcr.io/nvidia/tritonserver:26.04-py3`

Работа выполнена и замерена на Mac через Docker Desktop. В сравнении с Linux есть практические отличия: Docker Desktop запускает Linux VM, сетевой режим `host` работает иначе, поэтому для клиентских контейнеров используется `host.docker.internal`; NVIDIA GPU на этой машине недоступен, поэтому все измерения CPU-only.

## Запустить сервер

```bash
docker build -t cv-mlops-triton .
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 cv-mlops-triton
```

Сервер поднимает HTTP на `localhost:8000`, gRPC на `localhost:8001`, Prometheus-метрики на `localhost:8002`.

## Проверка запросов

В другом терминале:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-client.txt

python scripts/request_adder.py
python scripts/request_cv.py
python scripts/check_metrics.py
```

`check_metrics.py` проверяет не только наличие метрик, но и значения: после тестовых запросов `custom_inference_processing_seconds_total` должен быть больше `0` для обеих моделей, а `custom_inflight_requests` в состоянии покоя должен быть равен `0`.

Ожидаемые примеры вывода:

```text
simple_adder: проверка пройдена
1.00 + 3.00 = 4.00
2.50 + -0.50 = 2.00
-4.00 + 10.00 = 6.00
100.00 + -1.25 = 98.75
```

```text
tiny_cv_classifier: проверка пройдена
пример=0 class_id=<0..9> уверенность=<float>
пример=1 class_id=<0..9> уверенность=<float>
пример=2 class_id=<0..9> уверенность=<float>
пример=3 class_id=<0..9> уверенность=<float>
```

Проверять метрики вручную:

```bash
curl -s http://localhost:8002/metrics | grep -E 'custom_inference_processing_seconds_total|custom_inflight_requests'
```

Сохранить пример метрик в файл отчета:

```bash
curl -s http://localhost:8002/metrics \
  | rg 'custom_inference_processing_seconds_total|custom_inflight_requests' \
  | tee profiling/results/custom_metrics_sample.txt
```

## Performance Analyzer

`perf_analyzer` запускается из нашего собранного образа `cv-mlops-triton`: туда он попадает вместе с зависимостями `triton-model-analyzer`. Отдельный контейнер с набором средств разработки для этого проекта не нужен.

Пока Triton-сервер работает, запустить CV-профилирование:

```bash
docker run --rm cv-mlops-triton \
  perf_analyzer \
  -m tiny_cv_classifier \
  -u host.docker.internal:8000 \
  --shape IMAGE:3,32,32 \
  --concurrency-range 1:8:2 \
  --percentile=95
```

Для простой модели:

```bash
docker run --rm cv-mlops-triton \
  perf_analyzer \
  -m simple_adder \
  -u host.docker.internal:8000 \
  --shape A:1 \
  --shape B:1 \
  --concurrency-range 1:8:2 \
  --percentile=95
```

Замеры ниже выполнены локально на macOS `26.4.1`, Apple M5, Docker Desktop engine `29.4.0`, контейнерная платформа `linux/arm64`. Это реальные цифры для текущей машины.

| Модель | Одновременных запросов | Пропускная способность, infer/sec | Средняя задержка, us | p95 задержка, us | Примечания |
| --- | ---: | ---: | ---: | ---: | --- |
| `tiny_cv_classifier` | 1 | 1064.52 | 934 | 969 | исходная точка сравнения |
| `tiny_cv_classifier` | 3 | 1513.26 | 1978 | 2059 | пропускная способность растет, задержка почти удваивается |
| `tiny_cv_classifier` | 5 | 1776.82 | 2809 | 2946 | динамическое объединение запросов снижает число запусков модели |
| `tiny_cv_classifier` | 7 | 1770.35 | 3948 | 5027 | пропускная способность почти насыщена, p95 резко вырос |
| `simple_adder` | 1 | 2247.72 | 442 | 471 | исходная точка простой модели |
| `simple_adder` | 3 | 5248.62 | 569 | 639 | хороший рост пропускной способности |
| `simple_adder` | 5 | 6658.00 | 748 | 1037 | задержка растет умеренно |
| `simple_adder` | 7 | 7502.04 | 929 | 1248 | лучшая пропускная способность в переборе |

Файлы с полным выводом:

- `profiling/results/perf_tiny_cv_classifier.txt`
- `profiling/results/perf_simple_adder.txt`

Они сохранены командами вида:

```bash
docker run --rm cv-mlops-triton perf_analyzer \
  -m tiny_cv_classifier \
  -u host.docker.internal:8000 \
  --shape IMAGE:3,32,32 \
  --concurrency-range 1:8:2 \
  --percentile=95 \
  | tee profiling/results/perf_tiny_cv_classifier.txt
```

Анализ результатов Performance Analyzer:

- `tiny_cv_classifier` выходит на плато около `1.8k infer/sec`: при переходе с `5` на `7` одновременных запросов пропускная способность даже слегка снижается (`1776.82` -> `1770.35 infer/sec`), а p95 задержка растет с `2946` до `5027 us`.
- Основная причина насыщения CV-модели - Python backend и NumPy-вычисления внутри одной серверной конфигурации: при высокой параллельности запросы начинают дольше ждать в очереди, а не быстрее выполняться.
- Для CV-модели лучший практический режим в этом запуске - `5` одновременных запросов: почти максимальная пропускная способность при заметно меньшей p95 задержке, чем при `7`.
- `simple_adder` быстрее, потому что почти не выполняет вычислений: до `7502.04 infer/sec` при p95 `1248 us`. Здесь измеряются в основном накладные расходы HTTP, Triton Python backend и динамического объединения запросов.
- У `simple_adder` рост пропускной способности продолжается до `7` одновременных запросов, а у CV-модели уже нет.

## Model Analyzer

Model Analyzer установлен прямо в Dockerfile, потому что модель имеет Python-код и веса внутри репозитория. Запустить:

```bash
docker run --rm -v "$PWD:/workspace" cv-mlops-triton \
  model-analyzer profile -f /workspace/profiling/model_analyzer_config.yaml
```

Отчет:

```bash
docker run --rm -v "$PWD:/workspace" cv-mlops-triton \
  model-analyzer report \
  --checkpoint-directory /workspace/profiling/results/checkpoints \
  --export-path /workspace/profiling/results/reports
```

Конфигурация перебирает:

- `max_batch_size`: `16`, `32`
- `dynamic_batching.max_queue_delay_microseconds`: `0`, `250`
- `instance_group.count`: `1`, `2`, `4`
- `batch_sizes`: `8`, `16`
- `concurrency`: `4`, `8`, `16`

Model Analyzer успешно профилировал 13 конфигураций: 12 новых вариантов плюс исходную конфигурацию. Пропускная способность инференса и p99 задержка выгружены в CSV.

| Место | Конфигурация | Пропускная способность, infer/sec | p99 задержка | Детали | Вывод |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `tiny_cv_classifier_config_11`: `instance_group=4:CPU`, `max_batch_size=32`, `dynamic_batching.max_queue_delay_microseconds=250`, размер батча `16`, одновременных запросов `16` | 24007.5 | 12.7 ms | HTML/CSV | максимальная пропускная способность |
| 2 | `tiny_cv_classifier_config_11`: те же настройки, размер батча `16`, одновременных запросов `8` | 23698.1 | 7.9 ms | HTML/CSV | почти тот же максимум при меньшей задержке |
| 3 | `tiny_cv_classifier_config_4`: `instance_group=4:CPU`, `max_batch_size=16`, `dynamic_batching.max_queue_delay_microseconds=0`, размер батча `16`, одновременных запросов `16` | 23697.3 | 12.4 ms | HTML/CSV | почти равен лидеру без задержки очереди |
| 4 | `tiny_cv_classifier_config_5`: `instance_group=4:CPU`, `max_batch_size=32`, `dynamic_batching.max_queue_delay_microseconds=0`, размер батча `16`, одновременных запросов `8` | 23649.6 | 6.5 ms | HTML/CSV | лучший баланс в топе |
| 5 | `tiny_cv_classifier_config_3`: `instance_group=2:CPU`, `max_batch_size=32`, `dynamic_batching.max_queue_delay_microseconds=0`, размер батча `16`, одновременных запросов `8` | 14235.1 | 10.9 ms | HTML/CSV | заметно слабее `4:CPU` |
| 6 | `tiny_cv_classifier_config_default`: `instance_group=1:CPU`, `max_batch_size=16`, размер батча `16`, одновременных запросов `16` | 7324.5 | 39.4 ms | HTML/CSV | исходная конфигурация сильно медленнее |

Файлы Model Analyzer:

- `profiling/results/model_analyzer_profile.txt`
- `profiling/results/reports/results/metrics-model-inference.csv`
- `profiling/results/reports/reports/summaries/tiny_cv_classifier/result_summary.html`
- `profiling/results/reports/reports/detailed/tiny_cv_classifier_config_11/detailed_report.html`
- `profiling/results/reports/reports/detailed/tiny_cv_classifier_config_4/detailed_report.html`
- `profiling/results/reports/reports/detailed/tiny_cv_classifier_config_5/detailed_report.html`

`metrics-model-inference.csv` создан Model Analyzer автоматически при экспорте отчетов.

Анализ результатов Model Analyzer:

- Главный выигрыш дает рост `instance_group.count`: лучшая конфигурация с `1:CPU` дала `7420.1 infer/sec`, с `2:CPU` - `14235.1 infer/sec`, с `4:CPU` - `24007.5 infer/sec`. Масштабирование не идеально линейное, но оно самое интересное среди проверенных параметров.
- `instance_group=4:CPU` лучше использует CPU Docker VM: несколько экземпляров Python backend параллельно обрабатывают разные батчи и уменьшают влияние одного Python-процесса как узкого места.
- Увеличение `max_batch_size` с `16` до `32` полезно, когда нагрузка реально приходит большими батчами. Например, `config_11` с `max_batch_size=32` и батчем `16` дал максимум `24007.5 infer/sec`.
- Задержка очереди `250` мкс дала абсолютный максимум в `config_11`, но выигрыш относительно конфигураций без задержки небольшой: `24007.5 infer/sec` против `23649.6-23697.3 infer/sec`. При этом p99 задержка у максимального режима выше.
- Если оптимизировать только пропускную способность, выбрать `config_11`: `instance_group=4:CPU`, `max_batch_size=32`, `dynamic_batching.max_queue_delay_microseconds=250`.
- Если нужен лучший баланс задержки и пропускной способности, выбрать `config_5`: `instance_group=4:CPU`, `max_batch_size=32`, `dynamic_batching.max_queue_delay_microseconds=0`, batch `16`, concurrency `8`; он дает `23649.6 infer/sec` при p99 `6.5 ms`.
- Исходная конфигурация заметно хуже: `7324.5 infer/sec` и p99 `39.4 ms`. Подбор Model Analyzer улучшил пропускную способность примерно в `3.2` раза и одновременно снизил p99 задержку для сбалансированного варианта.
- Итоговый выбор для сдачи: `config_5` как более безопасный компромисс. Абсолютный максимум `config_11` можно упомянуть отдельно, но задержка очереди `250` мкс менее привлекательна, если важна предсказуемая задержка.

## Структура

```text
.
├── Dockerfile
├── model_repository
│   ├── simple_adder
│   └── tiny_cv_classifier
├── profiling
│   └── model_analyzer_config.yaml
├── scripts
│   ├── check_metrics.py
│   ├── generate_weights.py
│   ├── request_adder.py
│   └── request_cv.py
└── src/cv_mlops
```

## Источники

- [NVIDIA Triton Inference Server documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/contents.html)
- [Пользовательские метрики Triton Python backend](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/python_backend/README.html#custom-metrics)
- [Triton Model Analyzer configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/model_analyzer/docs/config_search.html)
