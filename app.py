from fastapi import FastAPI, Request
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from openai import AsyncOpenAI
import asyncpg
import os
import logging

app = FastAPI()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("serene-ai")

DB_URL = os.getenv("DATABASE_URL")
API_KEY = os.getenv("API_KEY", "your-secret")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

openai_client = AsyncOpenAI(
    api_key=OPENAI_API_KEY
)

embed_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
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


class Prompt(BaseModel):
    prompt: str


class EmbedRequest(BaseModel):
    text: str


async def get_connection():
    return await asyncpg.connect(DB_URL)


async def get_fragments(
    style_type,
    limit=8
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
        ORDER BY id DESC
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
        "Serene:"
    ]

    for token in stop_tokens:

        if token in text:
            text = text.split(token)[0]

    text = text.strip()

    text = text.replace('"', "")
    text = text.replace("\n", " ")

    while "  " in text:
        text = text.replace("  ", " ")

    return text.strip()


async def classify_style_type(
    user_input: str
):

    try:

        completion = await openai_client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[
                {
                    "role": "system",
                    "content": f"""
You are a conversational intent classifier.

VALID TYPES:
{", ".join(STYLE_TYPES)}

Classification examples:

hello -> greeting
hi -> greeting
how are you -> greeting
what do you think about toys -> opinion
pick one -> choice
why did that happen -> absurd_explanation
wtf was that -> reaction
you are stupid -> insult
bye -> farewell

Return ONLY the type name.
"""
                },
                {
                    "role": "user",
                    "content": user_input
                }
            ],
            temperature=0,
            max_tokens=8
        )

        result = (
            completion
            .choices[0]
            .message
            .content
            .lower()
            .strip()
            .replace('"', '')
            .replace(".", "")
        )

        for style_type in STYLE_TYPES:

            if result == style_type:
                return style_type

        return "reaction"

    except Exception as e:

        logger.error(
            f"Classifier error: {repr(e)}"
        )

        return "reaction"


def build_prompt(
    base_prompt,
    fragments,
    user_input,
    style_type
):

    fragment_block = "\n".join(
        fragments
    )

    return f"""
{base_prompt}

STYLE TYPE:
{style_type}

STYLE REFERENCES:

{fragment_block}

The style references above are examples
of tone and phrasing only.

They are NOT answers.

Create a completely NEW response.

CRITICAL RULES:
- NEVER repeat fragments exactly
- NEVER closely paraphrase fragments
- NEVER ask questions
- NEVER continue conversation
- NEVER invite further interaction
- NEVER include usernames
- NEVER include labels
- NEVER include quotation marks
- Keep response concise
- Output ONLY the response text

User:
{user_input}

Serene:
""".strip()


async def safe_generate(prompt: str):

    try:

        completion = await openai_client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.95,
            max_tokens=80
        )

        response = (
            completion
            .choices[0]
            .message
            .content
        )

        return clean_response(
            response
        )

    except Exception as e:

        logger.error(
            f"Generation error: {repr(e)}"
        )

        return (
            "something just burtated"
        )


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
        "model": "gpt-4.1-mini"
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

    if not content:
        return {
            "error": "missing content"
        }

    conn = await get_connection()

    try:

        async with conn.transaction():

            await conn.execute("""
                UPDATE prompt_config
                SET active = FALSE
                WHERE active = TRUE
            """)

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

    finally:

        await conn.close()

    return {
        "status": "updated"
    }
