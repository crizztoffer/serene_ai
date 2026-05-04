from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import httpx

app = FastAPI()

# Load embedding model (local, no API)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

OLLAMA_URL = "http://localhost:11434/api/generate"

class Prompt(BaseModel):
    prompt: str

class EmbedRequest(BaseModel):
    text: str

@app.post("/generate")
async def generate(req: Prompt):
    async with httpx.AsyncClient(timeout=120) as client:
        res = await client.post(
            OLLAMA_URL,
            json={
                "model": "llama3",
                "prompt": req.prompt,
                "stream": False
            }
        )
        return {"response": res.json()["response"]}

@app.post("/embed")
async def embed(req: EmbedRequest):
    vec = embed_model.encode(req.text).tolist()
    return {"embedding": vec}
