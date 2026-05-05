from fastapi import FastAPI, Request
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import asyncpg
import httpx
import os
import logging
import asyncio

app = FastAPI()

# --- LOGGING ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("serene-ai")

# --- ENV ---
DB_URL = os.getenv("DATABASE_URL")
API_KEY = os.getenv("API_KEY", "your-secret")
OLLAMA_URL = "http://localhost:11434/api/generate"

# --- MODEL ---
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# --- OLLAMA WAIT ---
async def wait_for_ollama():
    async with httpx.AsyncClient() as client:
        for _ in range(20):
            try:
                r = await client.get("http://localhost:11434/api/tags")
                if r.status_code == 200:
                    return True
            except:
                pass
            await asyncio.sleep(0.5)
    return False

# --- STARTUP ---
@app.on_event("startup")
async def startup():
    logger.info("Starting AI service...")

    if not DB_URL:
        logger.error("DATABASE_URL is NOT set")
    else:
        logger.info(f"DATABASE_URL detected (length={len(DB_URL)})")

    logger.info("Embedding model loaded")

    ready = await wait_for_ollama()
    logger.info(f"Ollama ready: {ready}")

    # warm model
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            await client.post(
                OLLAMA_URL,
                json={
                    "model": "phi3",
                    "prompt": "hello",
                    "stream": False,
                    "options": {"num_predict": 1}
                }
            )
        logger.info("Model warmed")
    except Exception as e:
        logger.error(f"Warmup failed: {e}")

# --- SCHEMAS ---
class Prompt(BaseModel):
    prompt: str

class EmbedRequest(BaseModel):
    text: str

# --- DB ---
async def get_connection():
    return await asyncpg.connect(DB_URL)

async def get_fragments(embedding, limit=3):
    conn = await get_connection()

    rows = await conn.fetch("""
        SELECT content
        FROM style_fragments
        ORDER BY embedding <-> $1
        LIMIT $2
    """, embedding, limit)

    await conn.close()

    return [r["content"] for r in rows]

async def get_active_prompt():
    conn = await get_connection()

    row = await conn.fetchrow("""
        SELECT content
        FROM prompt_config
        WHERE active = TRUE
        LIMIT 1
    """)

    await conn.close()

    return row["content"] if row else "You are Serene Branson."

# --- RESPONSE CLEANUP ---
def clean_response(text: str) -> str:
    if not text:
        return text

    # hard stops if model leaks prompt structure
    for stop_token in ["User:", "Respond as Serene:", "\n\nUser:"]:
        if stop_token in text:
            text = text.split(stop_token)[0]

    # trim excessive newlines
    text = text.strip()

    # keep first paragraph only
    text = text.split("\n\n")[0].strip()

    return text

# --- SAFE GENERATE ---
async def safe_generate(prompt: str):
    async with httpx.AsyncClient(timeout=120) as client:
        for _ in range(3):
            try:
                res = await client.post(
                    OLLAMA_URL,
                    json={
                        "model": "phi3",
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.7,
                            "num_predict": 40,

                            # 🔥 CRITICAL FIX
                            "stop": [
                                "User:",
                                "\nUser:",
                                "\n\nUser:",
                                "Respond as Serene:"
                            ]
                        }
                    }
                )

                data = res.json()

                if "response" in data:
                    return clean_response(data["response"])

                logger.warning(f"Ollama bad response: {data}")

            except Exception as e:
                logger.error(f"Ollama error: {e}")

            await asyncio.sleep(0.5)

    return "…it's—it's not, uh, coming through right now, a bit of a burtation..."

# --- ENDPOINTS ---

@app.post("/embed")
async def embed(req: EmbedRequest):
    vec = embed_model.encode(req.text).tolist()
    return {"embedding": vec}

@app.post("/generate")
async def generate(req: Prompt):
    response = await safe_generate(req.prompt)
    return {"response": response}

@app.post("/add-fragment")
async def add_fragment(data: dict, request: Request):

    if request.headers.get("x-api-key") != API_KEY:
        return {"error": "unauthorized"}

    content = data.get("content")

    embedding_list = embed_model.encode(content).tolist()
    embedding = "[" + ",".join(map(str, embedding_list)) + "]"

    conn = await get_connection()

    await conn.execute("""
        INSERT INTO style_fragments (content, embedding)
        VALUES ($1, $2)
    """, content, embedding)

    await conn.close()

    return {"status": "inserted"}

@app.post("/add-fragments")
async def add_fragments(data: dict, request: Request):

    if request.headers.get("x-api-key") != API_KEY:
        return {"error": "unauthorized"}

    fragments = data.get("fragments", [])

    conn = await get_connection()

    for content in fragments:
        embedding_list = embed_model.encode(content).tolist()
        embedding = "[" + ",".join(map(str, embedding_list)) + "]"

        await conn.execute("""
            INSERT INTO style_fragments (content, embedding)
            VALUES ($1, $2)
        """, content, embedding)

    await conn.close()

    return {"inserted": len(fragments)}

@app.post("/update-prompt")
async def update_prompt(data: dict, request: Request):

    if request.headers.get("x-api-key") != API_KEY:
        return {"error": "unauthorized"}

    content = data.get("content")

    conn = await get_connection()

    await conn.execute("UPDATE prompt_config SET active = FALSE")

    await conn.execute("""
        INSERT INTO prompt_config (name, content, active)
        VALUES ('live', $1, TRUE)
    """, content)

    await conn.close()

    return {"status": "updated"}

@app.post("/debug-generate")
async def debug_generate(data: dict):

    user_input = data.get("input")

    embedding_list = embed_model.encode(user_input).tolist()
    embedding = "[" + ",".join(map(str, embedding_list)) + "]"

    fragments = await get_fragments(embedding)
    base_prompt = await get_active_prompt()

    examples = "\n".join(f"- {f}" for f in fragments)

    prompt = f"""
{base_prompt}

Examples of your speech:
{examples}

User: {user_input}

Respond as Serene:
"""

    response = await safe_generate(prompt)

    return {
        "response": response,
        "fragments": fragments,
        "prompt": prompt
    }
