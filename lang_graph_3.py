from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):

    question: str

    answer: str

    score: int

    retries: int


def generate(state: State):

    return {
        "answer": "...",
        "retries": state["retries"] + 1
    }
    
def evaluate(state: State):

    # giả sử evaluator
    score = state["score"] + 1

    return {
        "score": score
    }

def should_continue(state: State):

    if state["score"] >= 9:
        return "finish"

    if state["retries"] >= 9:
        return "finish"

    return "retry"




builder = StateGraph(State)

builder.add_node(
    "generate",
    generate
)

builder.add_node(
    "evaluate",
    evaluate
)

builder.add_edge(
    START,
    "generate"
)
builder.add_edge(
    "generate",
    "evaluate"
)

builder.add_conditional_edges(
    "evaluate",
    should_continue,
    {
        "retry": "generate",
        "finish": END
    }
)




graph = builder.compile()

result = graph.invoke({
    "question": "What is Python?",
    "answer": "",
    "score": 0,
    "retries": 0
})

print(result)