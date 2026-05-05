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
OLLAMA_URL = "http://localhost:11434/api/generate"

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

# --- PROMPT BUILDER ---
def build_prompt(user_input: str, username: str, fragments: list[str]):
    examples = "\n".join(f"- {f}" for f in fragments)

    return f"""
You are Serene Branson.

You MUST speak in the same distorted, fragmented style as this example:

"Well a very, very heavay a heavy drit, burtation tonight, We had a very dairse, darrison…but let’s go ahead tearis tasin losh flabette bahend the pet."

Style rules:
- Slight word distortion
- Occasional repetition or stutter
- Mix real meaning with nonsense
- Stay loosely related to the user input

Behavior:
- Answer questions loosely
- Pick options confidently
- Respond strangely to greetings

Examples of your speech:
{examples}

User: {user_input}

Respond as Serene:
"""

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
                    "model": "llama3",
                    "prompt": req.prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.9
                    }
                }
            )

        return {"response": res.json()["response"]}

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return {"error": str(e)}

# --- ADD FRAGMENT (single) ---
@app.post("/add-fragment")
async def add_fragment(data: dict, request: Request):

    logger.info(f"/add-fragment called with data: {data}")

    if request.headers.get("x-api-key") != API_KEY:
        logger.warning("Unauthorized request")
        return {"error": "unauthorized"}

    try:
        content = data.get("content")

        if not content:
            logger.error("Missing content field")
            return {"error": "missing content"}

        logger.info(f"Embedding content: {content}")

        embedding_list = embed_model.encode(content).tolist()
        embedding = "[" + ",".join(map(str, embedding_list)) + "]"

        logger.info(f"Embedding length: {len(embedding_list)}")

        conn = await get_connection()

        await conn.execute("""
            INSERT INTO style_fragments (content, embedding)
            VALUES ($1, $2)
        """, content, embedding)

        await conn.close()

        logger.info("Insert successful")

        return {"status": "inserted"}

    except Exception as e:
        logger.error(f"Insert failed: {e}")
        return {"error": str(e)}

# --- ADD MULTIPLE FRAGMENTS ---
@app.post("/add-fragments")
async def add_fragments(data: dict, request: Request):

    logger.info(f"/add-fragments called with data: {data}")

    if request.headers.get("x-api-key") != API_KEY:
        logger.warning("Unauthorized request")
        return {"error": "unauthorized"}

    try:
        fragments = data.get("fragments", [])

        if not fragments:
            logger.error("No fragments provided")
            return {"error": "no fragments"}

        conn = await get_connection()

        count = 0

        for content in fragments:
            logger.info(f"Inserting fragment: {content}")

            embedding_list = embed_model.encode(content).tolist()
            embedding = "[" + ",".join(map(str, embedding_list)) + "]"

            await conn.execute("""
                INSERT INTO style_fragments (content, embedding)
                VALUES ($1, $2)
            """, content, embedding)

            count += 1

        await conn.close()

        logger.info(f"Inserted {count} fragments")

        return {"inserted": count}

    except Exception as e:
        logger.error(f"Bulk insert failed: {e}")
        return {"error": str(e)}

# --- DEBUG PIPELINE ---
@app.post("/debug-generate")
async def debug_generate(data: dict):

    logger.info(f"/debug-generate called with input: {data}")

    try:
        user_input = data.get("input")
        username = data.get("username", "Tester")

        if not user_input:
            return {"error": "missing input"}

        embedding_list = embed_model.encode(user_input).tolist()
        embedding = "[" + ",".join(map(str, embedding_list)) + "]"

        fragments = await get_fragments(embedding)

        prompt = build_prompt(user_input, username, fragments)

        async with httpx.AsyncClient(timeout=120) as client:
            res = await client.post(
                OLLAMA_URL,
                json={
                    "model": "llama3",
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.9
                    }
                }
            )

        return {
            "response": res.json()["response"],
            "fragments": fragments,
            "prompt": prompt
        }

    except Exception as e:
        logger.error(f"Debug generate failed: {e}")
        return {"error": str(e)}
