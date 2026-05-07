FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    curl \
    ca-certificates \
    procps \
    && rm -rf /var/lib/apt/lists/*

RUN curl -L https://github.com/ollama/ollama/releases/download/v0.1.48/ollama-linux-amd64 \
    -o /usr/local/bin/ollama \
    && chmod +x /usr/local/bin/ollama

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# preload Qwen 3B model
ARG MODEL=qwen2.5:3b-instruct-q4_K_M

RUN bash -c "\
    ollama serve & \
    sleep 8 && \
    ollama pull ${MODEL} && \
    pkill ollama \
"

COPY . .

ENV MODEL_NAME=qwen2.5:3b-instruct-q4_K_M

CMD ["bash", "-c", "ollama serve & uvicorn app:app --host 0.0.0.0 --port 8000"]
