from typing import TypedDict, Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


load_dotenv()


model = init_chat_model(
    "groq:llama-3.3-70b-versatile",
    temperature=0
)


# =========================
# STATE
# =========================

class State(TypedDict):
    question: str
    category: str
    answer: str


# =========================
# CLASSIFIER
# =========================

class Classification(BaseModel):
    category: Literal[
        "technical",
        "research",
        "athletic",
        "general"
    ]


classifier_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
Classify the question into exactly one category:

technical:
programming, software, AI, computer science

research:
academic papers, scientific research, literature review

athletic:
sport, e-sport, athlete

general:
everything else
"""
    ),
    ("human", "{question}")
])


classifier_chain = (
    classifier_prompt
    | model.with_structured_output(Classification)
)


def classify_node(state: State):

    result = classifier_chain.invoke({
        "question": state["question"]
    })

    return {
        "category": result.category
    }


# =========================
# ANSWER NODES
# =========================

def technical_node(state: State):

    response = model.invoke(
        f"""
You are a senior software engineer.

Answer clearly:

{state["question"]}
"""
    )

    return {
        "answer": response.content
    }


def research_node(state: State):

    response = model.invoke(
        f"""
You are an academic research assistant.

Answer this research-related question:

{state["question"]}
"""
    )

    return {
        "answer": response.content
    }

def athletic_node(state: State):
    
    response = model.invoke(
        state["question"]
    )
    
    return {
        "answer": response.content
    }

def general_node(state: State):

    response = model.invoke(
        state["question"]
    )

    return {
        "answer": response.content
    }


# =========================
# ROUTER
# =========================

def route_question(state: State):

    return state["category"]


# =========================
# GRAPH
# =========================

builder = StateGraph(State)

builder.add_node(
    "classify",
    classify_node
)

builder.add_node(
    "technical",
    technical_node
)

builder.add_node(
    "research",
    research_node
)

builder.add_node(
    "athletic",
    athletic_node
)

builder.add_node(
    "general",
    general_node
)

builder.add_edge(
    START,
    "classify"
)

builder.add_conditional_edges(
    "classify",
    route_question,
    {
        "technical": "technical",
        "research": "research",
        "athletic": "athletic",
        "general": "general"
    }
)

builder.add_edge(
    "technical",
    END
)

builder.add_edge(
    "research",
    END
)

builder.add_edge(
    "athletic",
    END
)

builder.add_edge(
    "general",
    END
)

graph = builder.compile()

question = input("Enter your question: ").split()
result = graph.invoke({
    "question": question,
    "category": "",
    "answer": ""
})

print(result["category"])
print(result["answer"])