import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from langgraph.graph import StateGraph, START, END


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError(
        "GROQ_API_KEY was not found. "
        "Make sure your .env file contains: GROQ_API_KEY=your_key"
    )


# ============================================================
# 2. CREATE THE LLM WITH LANGCHAIN
# ============================================================

# This is a currently supported Groq production model.
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)


# ============================================================
# 3. DEFINE LANGGRAPH STATE
# ============================================================

class AppState(TypedDict):
    question: str
    category: str
    answer: str



# ============================================================
# 4. BUILD LANGCHAIN CHAINS
# ============================================================

# ---------- Classification chain ----------

class ClassificationResult(BaseModel):
    category: Literal["technical", "general"] = Field(
        description="Classify the question as either technical or general."
    )


classifier_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You classify user questions.

Return:
- technical: programming, AI, software, computers, engineering
- general: everyday knowledge, casual questions, non-technical topics
""",
        ),
        ("human", "{question}"),
    ]
)

classifier_llm = llm.with_structured_output(ClassificationResult)

classifier_chain = classifier_prompt | classifier_llm


# ---------- Technical answer chain ----------

technical_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a senior software engineer and AI teacher.

Answer technical questions clearly.
Use simple explanations first, then give technical details.
Give a short code example when useful.
""",
        ),
        ("human", "{question}"),
    ]
)

technical_chain = technical_prompt | llm


# ---------- General answer chain ----------

general_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful assistant.
Answer general questions clearly and concisely.
""",
        ),
        ("human", "{question}"),
    ]
)

general_chain = general_prompt | llm


# ============================================================
# 5. TURN THE LANGCHAIN CHAINS INTO LANGGRAPH NODES
# ============================================================

def classify_question(state: AppState):
    """
    LangGraph node #1.

    Input:
        current State

    Internally:
        calls a LangChain chain

    Output:
        only the part of State that changed
    """

    result = classifier_chain.invoke(
        {
            "question": state["question"]
        }
    )

    print(f"\n[Node: classify_question] category = {result.category}")

    return {
        "category": result.category
    }


def answer_technical(state: AppState):
    """LangGraph node for technical questions."""

    response = technical_chain.invoke(
        {
            "question": state["question"]
        }
    )

    print("[Node: answer_technical] generating technical answer...")

    return {
        "answer": response.content
    }


def answer_general(state: AppState):
    """LangGraph node for general questions."""

    response = general_chain.invoke(
        {
            "question": state["question"]
        }
    )

    print("[Node: answer_general] generating general answer...")

    return {
        "answer": response.content
    }


# ============================================================
# 6. CREATE A ROUTER
# ============================================================

def route_question(
    state: AppState,
) -> Literal["technical", "general"]:
    """
    This function decides which node should run next.

    It does NOT answer the user.
    It only controls the graph flow.
    """

    return state["category"]


# ============================================================
# 7. BUILD THE LANGGRAPH WORKFLOW
# ============================================================

builder = StateGraph(AppState)

# Add nodes.
builder.add_node("classify", classify_question)
builder.add_node("technical_answer", answer_technical)
builder.add_node("general_answer", answer_general)

builder.add_edge(START, "classify")


# Conditional routing:
#
#                 classify
#                    |
#          +---------+---------+
#          |                   |
#     technical             general
#          |                   |
#          v                   v
# technical_answer      general_answer

builder.add_conditional_edges(
    "classify",
    route_question,
    {
        "technical": "technical_answer",
        "general": "general_answer",
    },
)


# Both answer nodes finish the workflow.
builder.add_edge("technical_answer", END)
builder.add_edge("general_answer", END)


# compile() converts the graph definition into something executable.
graph = builder.compile()


# ============================================================
# 8. RUN THE GRAPH
# ============================================================

def ask(question: str) -> str:
    """
    Run one question through the complete LangGraph workflow.

    graph.invoke(...) means:
        run the graph from START until END
        and return the final State.
    """

    initial_state: AppState = {
        "question": question,
        "category": "",
        "answer": "",
    }

    final_state = graph.invoke(initial_state)

    return final_state["answer"]


# ============================================================
# 9. SIMPLE TERMINAL CHAT LOOP
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LangChain + LangGraph + Groq Example")
    print("Type 'exit' to quit.")
    print("=" * 60)

    while True:
        user_question = input("\nYou: ").strip()

        if user_question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not user_question:
            continue

        try:
            answer = ask(user_question)

            print("\nAssistant:")
            print(answer)

        except Exception as exc:
            print(f"\nError: {exc}")