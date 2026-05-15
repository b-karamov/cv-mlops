FROM nvcr.io/nvidia/tritonserver:26.04-py3

ENV PYTHONPATH=/opt/cv-mlops/src

RUN python3 -m pip install --no-cache-dir triton-model-analyzer==1.53.0

COPY src /opt/cv-mlops/src
COPY model_repository /models

EXPOSE 8000 8001 8002

CMD ["tritonserver", "--model-repository=/models", "--allow-metrics=true"]
