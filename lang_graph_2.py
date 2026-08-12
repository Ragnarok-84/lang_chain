from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):

    question: str

    category: str

    answer: str


def classifier(state: State):

    question = state["question"]

    if "python" in question.lower():
        category = "technical"
    else:
        category = "general"

    return {
        "category": category
    }
    
def router(state: State):

    if state["category"] == "technical":
        return "tech"

    return "general"

def tech_agent(state: State):

    return {
        "answer":
        "Đây là câu trả lời technical"
    }


def general_agent(state: State):

    return {
        "answer":
        "Đây là câu trả lời general"
    }


builder = StateGraph(State)

builder.add_node(
    "classifier",
    classifier
)

builder.add_node(
    "tech_agent",
    tech_agent
)

builder.add_node(
    "general_agent",
    general_agent
)

builder.add_edge(
    START,
    "classifier"
)
builder.add_conditional_edges(
    "classifier",
    router,
    {
        "tech": "tech_agent",
        "general": "general_agent"
    }
)

builder.add_edge(
    "tech_agent",
    END
)

builder.add_edge(
    "general_agent",
    END
)

graph = builder.compile()

result = graph.invoke({
    "question": "What is Python?",
    "category": "",
    "answer": ""
})

print(result)