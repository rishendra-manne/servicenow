import os

from dotenv import load_dotenv
from fastapi import FastAPI, Query
from starlette.concurrency import run_in_threadpool

from databricks.sdk import WorkspaceClient
from openai import OpenAI
from microsoft_teams.apps import App, FastAPIAdapter

load_dotenv()


# -----------------------------
# SETTINGS
# -----------------------------

HOST = "https://" + os.environ["DATABRICKS_HOST"].removeprefix("https://").rstrip("/")
TOKEN = os.environ["DATABRICKS_TOKEN"]
INDEX = os.getenv("VS_INDEX", "workspace.default.itsm_exp_index")
LLM = os.getenv("LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")

w = WorkspaceClient(host=HOST, token=TOKEN)
llm = OpenAI(api_key=TOKEN, base_url=f"{HOST}/serving-endpoints", timeout=30)

FALLBACK = (
    "I couldn't find this in the knowledge base. "
    "Please contact the IT helpdesk."
)

SYSTEM_PROMPT = f"""You are an IT helpdesk assistant.
Answer using only the knowledge base articles provided.
Give short, clear steps and cite the article IDs you used.
If the articles don't answer the question, reply exactly: {FALLBACK}"""


# -----------------------------
# VECTOR SEARCH
# -----------------------------

def search(question, top=3):

    resp = w.vector_search_indexes.query_index(
        index_name=INDEX,
        columns=["id", "title", "content"],
        query_text=question,
        query_type="HYBRID",
        num_results=top,
    )

    return resp.result.data_array or []


# -----------------------------
# ANSWER GENERATION
# -----------------------------

def answer(question):

    rows = search(question)

    if not rows:
        return FALLBACK

    context = "\n\n".join(
        f"[{r[0]}] {r[1]}\n{r[2]}" for r in rows
    )

    response = llm.chat.completions.create(
        model=LLM,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Articles:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.1,
        max_tokens=600,
    )

    return response.choices[0].message.content


# -----------------------------
# FASTAPI APPLICATION
# -----------------------------

app = FastAPI(title="ITSM KB (experiment)")


@app.get("/")
def home():
    return {"status": "ITSM API running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/ask")
def ask(q: str = Query(..., min_length=1)):

    return {
        "question": q,
        "answer": answer(q)
    }


# -----------------------------
# MICROSOFT TEAMS INTEGRATION
# -----------------------------

adapter = FastAPIAdapter(app=app)

teams_app = App(http_server_adapter=adapter)


@teams_app.on_message
async def handle_message(ctx):

    question = (ctx.activity.text or "").strip()

    if not question:
        await ctx.send("Please enter an ITSM question.")
        return

    try:
        result = await run_in_threadpool(answer, question)
        await ctx.send(result)

    except Exception as e:
        print(f"Teams error: {e}")
        await ctx.send(
            "Something went wrong while retrieving "
            "the information. Please try again."
        )


@app.on_event("startup")
async def initialize_teams():

    await teams_app.initialize()

    print("Microsoft Teams bot initialized.")
    print("Messaging endpoint: /api/messages")
