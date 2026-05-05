FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y \
    curl \
    ca-certificates \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -L https://github.com/ollama/ollama/releases/download/v0.1.48/ollama-linux-amd64 \
    -o /usr/local/bin/ollama \
    && chmod +x /usr/local/bin/ollama

WORKDIR /app

# --- Install Python deps FIRST (cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- CACHE BUSTER (forces rebuild when model changes)
ARG MODEL=phi3

# --- PRELOAD MODEL (cached per MODEL value)
RUN bash -c "\
    ollama serve & \
    sleep 5 && \
    ollama pull ${MODEL} && \
    pkill ollama \
"

# --- Copy app LAST (this changes frequently)
COPY . .

# Runtime
CMD ["bash", "-c", "ollama serve & uvicorn app:app --host 0.0.0.0 --port 8000"]
