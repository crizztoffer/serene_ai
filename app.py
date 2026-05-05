from fastapi import FastAPI, Request
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import asyncpg
import httpx
import os

app = FastAPI()

# --- ENV ---
DB_URL = os.getenv("DATABASE_URL")
API_KEY = os.getenv("API_KEY", "your-secret")
OLLAMA_URL = "http://localhost:11434/api/generate"

# --- MODEL ---
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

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
    return await asyncpg.connect(DB_URL)

async def get_fragments(embedding, limit=6):
    conn = await get_connection()

    rows = await conn.fetch("""
        SELECT content
        FROM style_fragments
        ORDER BY embedding <-> $1
        LIMIT $2
    """, embedding, limit)

    await conn.close()

    return [r["content"] for r in rows]

# --- CORE ENDPOINTS ---

@app.post("/embed")
async def embed(req: EmbedRequest):
    vec = embed_model.encode(req.text).tolist()
    return {"embedding": vec}

@app.post("/generate")
async def generate(req: Prompt):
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

# --- ADD FRAGMENT (single) ---
@app.post("/add-fragment")
async def add_fragment(data: dict, request: Request):

    if request.headers.get("x-api-key") != API_KEY:
        return {"error": "unauthorized"}

    content = data["content"]

    embedding = embed_model.encode(content).tolist()

    conn = await get_connection()

    await conn.execute("""
        INSERT INTO style_fragments (content, embedding)
        VALUES ($1, $2)
    """, content, embedding)

    await conn.close()

    return {"status": "inserted"}

# --- ADD MULTIPLE FRAGMENTS ---
@app.post("/add-fragments")
async def add_fragments(data: dict, request: Request):

    if request.headers.get("x-api-key") != API_KEY:
        return {"error": "unauthorized"}

    fragments = data["fragments"]

    conn = await get_connection()

    for content in fragments:
        embedding = embed_model.encode(content).tolist()

        await conn.execute("""
            INSERT INTO style_fragments (content, embedding)
            VALUES ($1, $2)
        """, content, embedding)

    await conn.close()

    return {"inserted": len(fragments)}

# --- DEBUG PIPELINE ---
@app.post("/debug-generate")
async def debug_generate(data: dict):

    user_input = data["input"]
    username = data.get("username", "Tester")

    embedding = embed_model.encode(user_input).tolist()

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
