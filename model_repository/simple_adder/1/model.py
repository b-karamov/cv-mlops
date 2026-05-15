import json
import time

import triton_python_backend_utils as pb_utils

from cv_mlops.simple import add_arrays


class TritonPythonModel:
    """Адаптер Triton Python backend для модели сложения."""

    def initialize(self, args):
        """Инициализировать выходной тип и пользовательские метрики."""
        model_config = json.loads(args["model_config"])
        output_config = pb_utils.get_output_config_by_name(model_config, "SUM")
        self.output_dtype = pb_utils.triton_string_to_numpy(output_config["data_type"])
        self.model_name = args["model_name"]
        self.model_version = args["model_version"]
        self.inflight = 0

        labels = {"model": self.model_name, "version": self.model_version}
        self.processing_seconds_family = pb_utils.MetricFamily(
            name="custom_inference_processing_seconds_total",
            description="Суммарное реальное время обработки инференс-запросов в секундах",
            kind=pb_utils.MetricFamily.COUNTER,
        )
        self.processing_seconds_metric = self.processing_seconds_family.Metric(labels=labels)
        self.inflight_family = pb_utils.MetricFamily(
            name="custom_inflight_requests",
            description="Текущее количество инференс-запросов в обработке",
            kind=pb_utils.MetricFamily.GAUGE,
        )
        self.inflight_metric = self.inflight_family.Metric(labels=labels)
        self.inflight_metric.set(0.0)

    def execute(self, requests):
        """Обработать входные Triton-запросы и вернуть суммы тензоров."""
        responses = []
        self.inflight += len(requests)
        self.inflight_metric.set(float(self.inflight))
        start = time.perf_counter()

        try:
            for request in requests:
                a = pb_utils.get_input_tensor_by_name(request, "A").as_numpy()
                b = pb_utils.get_input_tensor_by_name(request, "B").as_numpy()
                result = add_arrays(a, b).astype(self.output_dtype)
                responses.append(
                    pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("SUM", result)])
                )
            return responses
        finally:
            elapsed = time.perf_counter() - start
            self.processing_seconds_metric.increment(float(elapsed))
            self.inflight -= len(requests)
            self.inflight_metric.set(float(self.inflight))

    def finalize(self):
        """Залогировать выгрузку модели из Triton."""
        print(f"Выгружается модель {self.model_name}, версия {self.model_version}")
