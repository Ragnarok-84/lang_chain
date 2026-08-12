import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


# ============================================================
# 1. Load .env
# ============================================================

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env")


# ============================================================
# 2. System prompt
# ============================================================

SYSTEM_PROMPT = """
You are a literary data assistant.

You can use fetch_text_from_url to load text from a URL.

Important:
- Base your answer only on the text returned by the tool.
- Do not invent information.
- Keep answers concise when the user requests a short answer.
"""


# ============================================================
# 3. Tool
# ============================================================

@tool
def fetch_text_from_url(url: str) -> str:
    """
    Fetch text from a URL.

    The returned text is truncated to prevent the LLM context
    from becoming too large for the Groq API rate limit.
    """

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent":
            "Mozilla/5.0 (compatible; quickstart-research/1.0)"
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()

    except urllib.error.URLError as e:
        return f"Fetch failed: {e}"

    text = raw.decode(
        "utf-8",
        errors="replace"
    )

    # IMPORTANT:
    # Do not send the whole Gutenberg book into the agent context.
    MAX_CHARACTERS = 12_000

    if len(text) > MAX_CHARACTERS:
        text = text[:MAX_CHARACTERS]

        text += (
            "\n\n[NOTE: The document was truncated "
            "to the first 12,000 characters.]"
        )

    return text


# ============================================================
# 4. Model
# ============================================================

model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0.2,

    # DO NOT use 25000 here.
    max_tokens=500,

    timeout=120,
)


# ============================================================
# 5. Memory/checkpointer
# ============================================================

checkpointer = InMemorySaver()


# ============================================================
# 6. Create agent
# ============================================================

agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)


# ============================================================
# 7. User request
# ============================================================

content = """
Fetch the text at this URL and summarize the returned text
in exactly two sentences:

https://www.gutenberg.org/cache/epub/1661/pg1661.txt

Do not perform line counting.
"""


# ============================================================
# 8. Invoke agent
# ============================================================

agent_result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": content
            }
        ]
    },
    config={
        "configurable": {
            "thread_id": "sherlock-lc-001"
        }
    },
)


# ============================================================
# 9. Print result
# ============================================================

print("\n=== Agent result ===")

print(
    agent_result["messages"][-1].content
)