FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama (pinned binary)
RUN curl -L https://github.com/ollama/ollama/releases/download/v0.1.48/ollama-linux-amd64 \
    -o /usr/local/bin/ollama \
    && chmod +x /usr/local/bin/ollama

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# --- IMPORTANT PART ---
# Start ollama, pull model, then stop it (all in one layer)
RUN bash -c "\
    ollama serve & \
    sleep 5 && \
    ollama pull llama3 && \
    pkill ollama \
"

# --- runtime ---
CMD ["bash", "-c", "ollama serve & uvicorn app:app --host 0.0.0.0 --port 8000"]
