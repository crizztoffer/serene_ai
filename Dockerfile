FROM python:3.11-slim

# Install required system packages (including procps for pkill)
RUN apt-get update && apt-get install -y \
    curl \
    ca-certificates \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama (pinned binary)
RUN curl -L https://github.com/ollama/ollama/releases/download/v0.1.48/ollama-linux-amd64 \
    -o /usr/local/bin/ollama \
    && chmod +x /usr/local/bin/ollama

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code
COPY . .

# Preload model during build (this is the fix)
RUN bash -c "\
    ollama serve & \
    sleep 5 && \
    ollama pull llama3 && \
    pkill ollama \
"

# Start services at runtime (no pull here anymore)
CMD ["bash", "-c", "ollama serve & uvicorn app:app --host 0.0.0.0 --port 8000"]
