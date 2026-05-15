import json
import time

import triton_python_backend_utils as pb_utils

from cv_mlops.tiny_cv import TinyCVClassifier, load_weights, version_directory_from_triton_args


class TritonPythonModel:
    """Адаптер Triton Python backend для малой CV-модели."""

    def initialize(self, args):
        """Загрузить веса, создать классификатор и зарегистрировать метрики."""
        model_config = json.loads(args["model_config"])
        probs_config = pb_utils.get_output_config_by_name(model_config, "PROBS")
        class_config = pb_utils.get_output_config_by_name(model_config, "CLASS_ID")
        self.probs_dtype = pb_utils.triton_string_to_numpy(probs_config["data_type"])
        self.class_dtype = pb_utils.triton_string_to_numpy(class_config["data_type"])
        self.model_name = args["model_name"]
        self.model_version = args["model_version"]
        self.inflight = 0

        model_dir = version_directory_from_triton_args(args)
        self.classifier = TinyCVClassifier(load_weights(model_dir / "weights.npz"))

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
        """Обработать входные изображения и вернуть вероятности с классами."""
        responses = []
        self.inflight += len(requests)
        self.inflight_metric.set(float(self.inflight))
        start = time.perf_counter()

        try:
            for request in requests:
                image = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy()
                probs, class_ids = self.classifier.predict(image)
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[
                            pb_utils.Tensor("PROBS", probs.astype(self.probs_dtype)),
                            pb_utils.Tensor("CLASS_ID", class_ids.astype(self.class_dtype)),
                        ]
                    )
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
