# Hugging Face Space (Docker): CPU-only demo of the ancholik translator.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "transformers>=5" sentencepiece "protobuf>=7.36.1" huggingface_hub \
    "normalizer @ git+https://github.com/csebuetnlp/normalizer"

# The model is baked into the image, so the running app never needs the network.
RUN hf download __MODEL_REPO__ --local-dir models/banglat5-ancholik
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY --chown=user src src
EXPOSE 7860
CMD ["python", "src/app.py", "--public", "--threads", "2"]
