FROM python:3.12-slim

# Lets this ordinary web server run on AWS Lambda. It does nothing elsewhere.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY models/unet_fp32.onnx models/unet_int8.onnx ./models/

RUN useradd --system app
USER app

ENV PORT=8080 AWS_LWA_READINESS_CHECK_PATH=/health PYTHONUNBUFFERED=1
EXPOSE 8080
CMD ["uvicorn", "em_denoiser.api:app", "--host", "0.0.0.0", "--port", "8080"]
