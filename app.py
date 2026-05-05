from fastapi import FastAPI, Request
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import asyncpg
import httpx
import os
import logging

app = FastAPI()

# --- LOGGING ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("serene-ai")

# --- ENV ---
DB_URL = os.getenv("DATABASE_URL")
API_KEY = os.getenv("API_KEY", "your-secret")
OLLAMA_URL = "http://localhost:11434/api/chat"  # FIXED

# --- MODEL ---
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# --- STARTUP CHECK ---
@app.on_event("startup")
async def startup():
    logger.info("Starting AI service...")

    if not DB_URL:
        logger.error("DATABASE_URL is NOT set")
    else:
        logger.info(f"DATABASE_URL detected (length={len(DB_URL)})")

    logger.info("Embedding model loaded")

# --- SCHEMAS ---
class Prompt(BaseModel):
    prompt: str

class EmbedRequest(BaseModel):
    text: str

# --- DB HELPERS ---
async def get_connection():
    try:
        conn = await asyncpg.connect(DB_URL)
        logger.info("DB connection established")
        return conn
    except Exception as e:
        logger.error(f"DB connection failed: {e}")
        raise

async def get_fragments(embedding, limit=6):
    try:
        conn = await get_connection()

        rows = await conn.fetch("""
            SELECT content
            FROM style_fragments
            ORDER BY embedding <-> $1
            LIMIT $2
        """, embedding, limit)

        await conn.close()

        logger.info(f"Retrieved {len(rows)} fragments")

        return [r["content"] for r in rows]

    except Exception as e:
        logger.error(f"Fragment retrieval failed: {e}")
        return []

# --- GET ACTIVE PROMPT ---
async def get_active_prompt():
    try:
        conn = await get_connection()

        row = await conn.fetchrow("""
            SELECT content
            FROM prompt_config
            WHERE active = TRUE
            LIMIT 1
        """)

        await conn.close()

        if not row:
            logger.warning("No active prompt found, using fallback")
            return "You are Serene Branson."

        return row["content"]

    except Exception as e:
        logger.error(f"Failed to fetch prompt: {e}")
        return "You are Serene Branson."

# --- CORE ENDPOINTS ---

@app.post("/embed")
async def embed(req: EmbedRequest):
    try:
        vec = embed_model.encode(req.text).tolist()
        return {"embedding": vec}
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        return {"error": str(e)}

@app.post("/generate")
async def generate(req: Prompt):
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            res = await client.post(
                OLLAMA_URL,
                json={
                    "model": "llama3:instruct",
                    "messages": [
                        {"role": "user", "content": req.prompt}
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.9,
                        "num_predict": 60
                    }
                }
            )

        return {"response": res.json()["message"]["content"]}

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return {"error": str(e)}

# --- ADD FRAGMENT ---
@app.post("/add-fragment")
async def add_fragment(data: dict, request: Request):

    logger.info(f"/add-fragment called with data: {data}")

    if request.headers.get("x-api-key") != API_KEY:
        logger.warning("Unauthorized request")
        return {"error": "unauthorized"}

    try:
        content = data.get("content")

        if not content:
            return {"error": "missing content"}

        embedding_list = embed_model.encode(content).tolist()
        embedding = "[" + ",".join(map(str, embedding_list)) + "]"

        conn = await get_connection()

        await conn.execute("""
            INSERT INTO style_fragments (content, embedding)
            VALUES ($1, $2)
        """, content, embedding)

        await conn.close()

        return {"status": "inserted"}

    except Exception as e:
        logger.error(f"Insert failed: {e}")
        return {"error": str(e)}

# --- ADD MULTIPLE FRAGMENTS ---
@app.post("/add-fragments")
async def add_fragments(data: dict, request: Request):

    logger.info(f"/add-fragments called")

    if request.headers.get("x-api-key") != API_KEY:
        return {"error": "unauthorized"}

    try:
        fragments = data.get("fragments", [])

        conn = await get_connection()
        count = 0

        for content in fragments:
            embedding_list = embed_model.encode(content).tolist()
            embedding = "[" + ",".join(map(str, embedding_list)) + "]"

            await conn.execute("""
                INSERT INTO style_fragments (content, embedding)
                VALUES ($1, $2)
            """, content, embedding)

            count += 1

        await conn.close()

        return {"inserted": count}

    except Exception as e:
        logger.error(f"Bulk insert failed: {e}")
        return {"error": str(e)}

# --- UPDATE PROMPT ---
@app.post("/update-prompt")
async def update_prompt(data: dict, request: Request):

    if request.headers.get("x-api-key") != API_KEY:
        return {"error": "unauthorized"}

    try:
        content = data.get("content")

        if not content:
            return {"error": "missing content"}

        conn = await get_connection()

        await conn.execute("UPDATE prompt_config SET active = FALSE")

        await conn.execute("""
            INSERT INTO prompt_config (name, content, active)
            VALUES ('live', $1, TRUE)
        """, content)

        await conn.close()

        return {"status": "updated"}

    except Exception as e:
        logger.error(f"Prompt update failed: {e}")
        return {"error": str(e)}

# --- DEBUG PIPELINE ---
@app.post("/debug-generate")
async def debug_generate(data: dict):

    try:
        user_input = data.get("input")

        if not user_input:
            return {"error": "missing input"}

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

        async with httpx.AsyncClient(timeout=120) as client:
            res = await client.post(
                OLLAMA_URL,
                json={
                    "model": "llama3:instruct",
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.9,
                        "num_predict": 60
                    }
                }
            )

        return {
            "response": res.json()["message"]["content"],
            "fragments": fragments,
            "prompt": prompt
        }

    except Exception as e:
        logger.error(f"Debug generate failed: {e}")
        return {"error": str(e)}
