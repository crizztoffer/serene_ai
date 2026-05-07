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

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "qwen2.5:3b-instruct-q4_K_M"
)

OLLAMA_URL = "http://localhost:11434/api/generate"

embed_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

MODEL_READY = False

WAKEUP_MESSAGE = (
    "Serene is waking up. Try again in 10 minutes. "
    "If the problem continues to burtate, tell Crizz P."
)

STYLE_TYPES = [
    "absurd_explanation",
    "reaction",
    "choice",
    "opinion",
    "denial",
    "threat",
    "greeting",
    "farewell",
    "insult",
    "deflection",
    "confusion",
    "hype",
    "skeptical",
    "warning",
    "excited",
    "dismissive"
]


async def wait_for_ollama():

    async with httpx.AsyncClient() as client:

        for _ in range(40):

            try:

                r = await client.get(
                    "http://localhost:11434/api/tags"
                )

                if r.status_code == 200:
                    return True

            except Exception:
                pass

            await asyncio.sleep(1)

    return False


async def ensure_model_loaded():

    async with httpx.AsyncClient(
        timeout=180
    ) as client:

        for _ in range(60):

            try:

                r = await client.get(
                    "http://localhost:11434/api/tags"
                )

                data = r.json()

                models = data.get(
                    "models",
                    []
                )

                for model in models:

                    if MODEL_NAME in model.get(
                        "name",
                        ""
                    ):
                        return True

            except Exception:
                pass

            await asyncio.sleep(1)

    return False


@app.on_event("startup")
async def startup():

    global MODEL_READY

    logger.info(
        "Starting AI service..."
    )

    logger.info(
        f"Using model: {MODEL_NAME}"
    )

    ready = await wait_for_ollama()

    logger.info(
        f"Ollama ready: {ready}"
    )

    loaded = await ensure_model_loaded()

    logger.info(
        f"Model available: {loaded}"
    )

    MODEL_READY = loaded


class Prompt(BaseModel):
    prompt: str


class EmbedRequest(BaseModel):
    text: str


async def get_connection():
    return await asyncpg.connect(DB_URL)


async def get_fragments(
    style_type,
    limit=5
):

    conn = await get_connection()

    rows = await conn.fetch("""
        SELECT content
        FROM style_fragments
        WHERE style_type = $1
        ORDER BY RANDOM()
        LIMIT $2
    """, style_type, limit)

    await conn.close()

    return [
        r["content"]
        for r in rows
    ]


async def get_active_prompt():

    conn = await get_connection()

    row = await conn.fetchrow("""
        SELECT content
        FROM prompt_config
        WHERE active = TRUE
        LIMIT 1
    """)

    await conn.close()

    return (
        row["content"]
        if row
        else "You are Serene."
    )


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

    if "?" in text:
        text = text.split("?")[0].strip()

    text = text.replace('"', "")
    text = text.replace("\n", " ")

    return text.strip()


async def safe_generate_raw(
    prompt: str,
    temperature=0.2,
    num_predict=16
):

    global MODEL_READY

    if not MODEL_READY:
        return None

    async with httpx.AsyncClient(
        timeout=180
    ) as client:

        try:

            res = await client.post(
                OLLAMA_URL,
                json={
                    "model": MODEL_NAME,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {

                        "temperature": temperature,
                        "top_p": 0.9,

                        "num_predict": num_predict,
                        "num_ctx": 512
                    }
                }
            )

            if res.status_code != 200:

                logger.error(
                    f"Classifier error: {res.text}"
                )

                return None

            data = res.json()

            return data.get(
                "response",
                ""
            ).strip()

        except Exception as e:

            logger.error(
                f"Classifier exception: {repr(e)}"
            )

            return None


async def classify_style_type(
    user_input: str
):

    classifier_prompt = f"""
You are selecting a conversational style category.

AVAILABLE TYPES:
{", ".join(STYLE_TYPES)}

User message:
"{user_input}"

Choose the BEST matching type.

Output ONLY the type name.
""".strip()

    result = await safe_generate_raw(
        classifier_prompt,
        temperature=0.1,
        num_predict=8
    )

    if not result:
        return "reaction"

    result = (
        result
        .lower()
        .strip()
        .replace('"', '')
    )

    for style_type in STYLE_TYPES:

        if style_type == result:
            return style_type

    return "reaction"


def build_prompt(
    base_prompt,
    fragments,
    user_input,
    style_type
):

    fragment_block = "\n".join(
        f'"{fragment}"'
        for fragment in fragments
    )

    return f"""
{base_prompt}

REFERENCE STYLE FRAGMENTS
(RESPONSE TYPE: {style_type}):

{fragment_block}

The above are historical utterances.

They are NOT direct answers.

Absorb:
- wording style
- rhythm
- cadence
- vocabulary
- phrasing

Do NOT copy them directly.

Generate a NEW response.

IMPORTANT:
- output ONLY the reply itself
- never continue the conversation
- never ask follow-up questions
- never ask the user anything
- never request clarification
- never invite further interaction
- never output labels
- never output usernames
- never output quotation marks
- keep the response self-contained

User: {user_input}

Serene:
""".strip()


async def safe_generate(prompt: str):

    global MODEL_READY

    if not MODEL_READY:
        return WAKEUP_MESSAGE

    async with httpx.AsyncClient(
        timeout=180
    ) as client:

        for _ in range(3):

            try:

                res = await client.post(
                    OLLAMA_URL,
                    json={
                        "model": MODEL_NAME,
                        "prompt": prompt,
                        "stream": False,
                        "keep_alive": "30m",
                        "options": {

                            "temperature": 0.82,
                            "top_p": 0.90,
                            "repeat_penalty": 1.15,

                            "num_predict": 32,
                            "num_ctx": 1536,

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

                if res.status_code != 200:

                    logger.error(
                        f"Ollama returned "
                        f"{res.status_code}: "
                        f"{res.text}"
                    )

                    continue

                data = res.json()

                if "response" in data:

                    response = clean_response(
                        data["response"]
                    )

                    return response

                logger.error(
                    f"Invalid Ollama response: "
                    f"{data}"
                )

            except Exception as e:

                logger.error(
                    f"Ollama error: "
                    f"{repr(e)}"
                )

            await asyncio.sleep(0.5)

    return WAKEUP_MESSAGE


@app.post("/embed")
async def embed(req: EmbedRequest):

    vec = embed_model.encode(
        req.text
    ).tolist()

    return {
        "embedding": vec
    }


@app.post("/generate")
async def generate(req: Prompt):

    response = await safe_generate(
        req.prompt
    )

    return {
        "response": response
    }


@app.post("/debug-generate")
async def debug_generate(data: dict):

    global MODEL_READY

    if not MODEL_READY:

        return {
            "response": WAKEUP_MESSAGE,
            "fragments": [],
            "prompt": None,
            "model": MODEL_NAME
        }

    user_input = data.get("input")

    style_type = await classify_style_type(
        user_input
    )

    fragments = await get_fragments(
        style_type
    )

    base_prompt = await get_active_prompt()

    final_prompt = build_prompt(
        base_prompt,
        fragments,
        user_input,
        style_type
    )

    response = await safe_generate(
        final_prompt
    )

    return {
        "response": response,
        "style_type": style_type,
        "fragments": fragments,
        "prompt": final_prompt,
        "model": MODEL_NAME
    }


@app.post("/add-fragment")
async def add_fragment(
    data: dict,
    request: Request
):

    if (
        request.headers.get("x-api-key")
        != API_KEY
    ):
        return {
            "error": "unauthorized"
        }

    content = data.get("content")
    style_type = data.get("style_type")

    if not content or not style_type:

        return {
            "error":
            "missing content or style_type"
        }

    embedding_list = embed_model.encode(
        content
    ).tolist()

    embedding = "[" + ",".join(
        map(str, embedding_list)
    ) + "]"

    conn = await get_connection()

    await conn.execute("""
        INSERT INTO style_fragments (
            content,
            embedding,
            style_type
        )
        VALUES ($1, $2, $3)
    """, content, embedding, style_type)

    await conn.close()

    return {
        "status": "inserted"
    }


@app.post("/add-fragments")
async def add_fragments(
    data: dict,
    request: Request
):

    if (
        request.headers.get("x-api-key")
        != API_KEY
    ):
        return {
            "error": "unauthorized"
        }

    fragments = data.get(
        "fragments",
        []
    )

    style_type = data.get(
        "style_type"
    )

    if not style_type:

        return {
            "error":
            "missing style_type"
        }

    conn = await get_connection()

    for content in fragments:

        embedding_list = embed_model.encode(
            content
        ).tolist()

        embedding = "[" + ",".join(
            map(str, embedding_list)
        ) + "]"

        await conn.execute("""
            INSERT INTO style_fragments (
                content,
                embedding,
                style_type
            )
            VALUES ($1, $2, $3)
        """, content, embedding, style_type)

    await conn.close()

    return {
        "inserted": len(fragments)
    }


@app.post("/update-prompt")
async def update_prompt(
    data: dict,
    request: Request
):

    if (
        request.headers.get("x-api-key")
        != API_KEY
    ):
        return {
            "error": "unauthorized"
        }

    content = data.get("content")

    conn = await get_connection()

    await conn.execute(
        "UPDATE prompt_config "
        "SET active = FALSE"
    )

    await conn.execute("""
        INSERT INTO prompt_config (
            name,
            content,
            active
        )
        VALUES (
            'live',
            $1,
            TRUE
        )
    """, content)

    await conn.close()

    return {
        "status": "updated"
    }
