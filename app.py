
from fastapi import FastAPI, Request
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import asyncpg
import httpx
import os
import logging
import asyncio

app = FastAPI()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("serene-ai")

DB_URL = os.getenv("DATABASE_URL")
API_KEY = os.getenv("API_KEY", "your-secret")

# Qwen model
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "qwen2.5:7b-instruct-q4_K_M"
)

OLLAMA_URL = "http://localhost:11434/api/generate"

embed_model = SentenceTransformer("all-MiniLM-L6-v2")


async def wait_for_ollama():
    async with httpx.AsyncClient() as client:
        for _ in range(40):
            try:
                r = await client.get("http://localhost:11434/api/tags")

                if r.status_code == 200:
                    return True

            except Exception:
                pass

            await asyncio.sleep(1)

    return False


@app.on_event("startup")
async def startup():

    logger.info("Starting AI service...")
    logger.info(f"Using model: {MODEL_NAME}")

    ready = await wait_for_ollama()
    logger.info(f"Ollama ready: {ready}")

    try:
        async with httpx.AsyncClient(timeout=180) as client:
            await client.post(
                OLLAMA_URL,
                json={
                    "model": MODEL_NAME,
                    "prompt": "hello",
                    "stream": False,
                    "options": {
                        "num_predict": 1
                    }
                }
            )

        logger.info("Qwen warmup complete")

    except Exception as e:
        logger.error(f"Warmup failed: {e}")


class Prompt(BaseModel):
    prompt: str


class EmbedRequest(BaseModel):
    text: str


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


async def get_active_prompt():

    conn = await get_connection()

    row = await conn.fetchrow("""
        SELECT content
        FROM prompt_config
        WHERE active = TRUE
        LIMIT 1
    """)

    await conn.close()

    return row["content"] if row else "You are Serene."


def clean_response(text: str):

    if not text:
        return text

    stop_tokens = [
        "User:",
        "Assistant:",
        "System:",
        "Respond as Serene:",
        "<|im_end|>"
    ]

    for token in stop_tokens:
        if token in text:
            text = text.split(token)[0]

    text = text.strip()
    text = text.split("\n\n")[0].strip()

    return text


def build_prompt(base_prompt, fragments, user_input):

    fragment_block = "\n".join(
        f"- {fragment}" for fragment in fragments
    )

    return f"""
You are Serene, a real Discord user.

{base_prompt}

BEHAVIOR RULES:
- Never speak like an AI assistant
- Never explain yourself
- Never narrate actions
- Keep replies concise
- Match Discord texting style
- Avoid formal language
- Stay emotionally consistent
- Never break character

STYLE EXAMPLES:
{fragment_block}

EXAMPLES:

User: im cooked bro
Serene: nah you'll recover

User: should i text her
Serene: depends what happened

User: gm
Serene: yo

IMPORTANT:
- stay in character
- keep responses natural
- never sound like ChatGPT
- output only the message itself

User: {user_input}

Serene:
""".strip()


async def safe_generate(prompt: str):

    async with httpx.AsyncClient(timeout=180) as client:

        for _ in range(3):

            try:

                res = await client.post(
                    OLLAMA_URL,
                    json={
                        "model": MODEL_NAME,
                        "prompt": prompt,
                        "stream": False,
                        "options": {

                            "temperature": 0.72,
                            "top_p": 0.88,
                            "repeat_penalty": 1.12,

                            "num_predict": 60,
                            "num_ctx": 4096,

                            "stop": [
                                "User:",
                                "Serene:",
                                "Assistant:",
                                "\nUser:",
                                "\n\nUser:"
                            ]
                        }
                    }
                )

                data = res.json()

                if "response" in data:
                    return clean_response(data["response"])

            except Exception as e:
                logger.error(f"Ollama error: {e}")

            await asyncio.sleep(0.5)

    return "idk"


@app.post("/embed")
async def embed(req: EmbedRequest):

    vec = embed_model.encode(req.text).tolist()

    return {"embedding": vec}


@app.post("/generate")
async def generate(req: Prompt):

    response = await safe_generate(req.prompt)

    return {"response": response}


@app.post("/debug-generate")
async def debug_generate(data: dict):

    user_input = data.get("input")

    embedding_list = embed_model.encode(user_input).tolist()
    embedding = "[" + ",".join(map(str, embedding_list)) + "]"

    fragments = await get_fragments(embedding)

    base_prompt = await get_active_prompt()

    final_prompt = build_prompt(
        base_prompt,
        fragments,
        user_input
    )

    response = await safe_generate(final_prompt)

    return {
        "response": response,
        "fragments": fragments,
        "prompt": final_prompt,
        "model": MODEL_NAME
    }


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

    await conn.execute(
        "UPDATE prompt_config SET active = FALSE"
    )

    await conn.execute("""
        INSERT INTO prompt_config (name, content, active)
        VALUES ('live', $1, TRUE)
    """, content)

    await conn.close()

    return {"status": "updated"}
