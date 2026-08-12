from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):

    text: str

    cleaned_text: str

    sentiment: str

    answer: str


def clean_text(state: State):

    cleaned = state["text"].strip().lower()

    return {
        "cleaned_text": cleaned
    }
    
def analyze_text(state: State):

    text = state["cleaned_text"]

    sentiment = (
        "positive"
        if "tốt" in text
        else "negative"
    )

    return {
        "sentiment": sentiment
    }
    
def generate_answer(state: State):

    return {
        "answer":
        f"Sentiment = {state['sentiment']}"
    }


builder = StateGraph(State)

builder.add_node("clean_text", clean_text)
builder.add_node("analyze_text", analyze_text)
builder.add_node("generate_answer", generate_answer)

builder.add_edge(START, "clean_text")
builder.add_edge("clean_text", "analyze_text")
builder.add_edge("analyze_text", "generate_answer")
builder.add_edge("generate_answer", END)

graph = builder.compile()

result = graph.stream({
    "text": "bạn là người tốt",
    "cleaned_text": "",
    "sentiment": "",
    "answer": ""
})

print(list(result))