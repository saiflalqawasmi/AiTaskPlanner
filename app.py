import os
from typing import List, Dict, Any, TypedDict
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask, render_template, request
from pydantic import BaseModel, Field

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

app = Flask(__name__)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ---------------------------------------------------------------------------
# 1. State Definition & Structured Output Models
# ---------------------------------------------------------------------------

class TaskItem(BaseModel):
    title: str = Field(description="Title of the subtask")
    description: str = Field(description="Short description of what needs to be done")
    category: str = Field(default="", description="Work, Study, or Personal")
    priority: str = Field(default="", description="High, Medium, or Low based on urgency and importance")

class WorkflowState(TypedDict):
    raw_input: str
    summary: str
    subtasks: List[Dict[str, Any]]
    smart_plan: str

# Structured Schemas for JSON parsing
class SubtasksOutput(BaseModel):
    subtasks: List[TaskItem]

class ClassifiedOutput(BaseModel):
    subtasks: List[TaskItem]

class PrioritizedOutput(BaseModel):
    subtasks: List[TaskItem]

# ---------------------------------------------------------------------------
# 2. Graph Nodes
# ---------------------------------------------------------------------------

def summarization_node(state: WorkflowState) -> Dict[str, Any]:
    """Summarizes raw user input and breaks it into actionable subtasks."""
    parser = JsonOutputParser(pydantic_object=SubtasksOutput)
    
    prompt = PromptTemplate(
        template=(
            "You are a task management assistant.\n"
            "Analyze the user's task input below.\n"
            "1. Generate a concise 1-2 sentence overall summary.\n"
            "2. Break down the user input into clear, discrete subtasks.\n\n"
            "User Input:\n{raw_input}\n\n"
            "{format_instructions}"
        ),
        input_variables=["raw_input"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    summary_prompt = PromptTemplate.from_template("Summarize the following task input in 1-2 sentences:\n\n{raw_input}")
    summary_chain = summary_prompt | llm
    summary_res = summary_chain.invoke({"raw_input": state["raw_input"]}).content
    
    subtasks_chain = prompt | llm | parser
    subtasks_res = subtasks_chain.invoke({"raw_input": state["raw_input"]})
    
    return {
        "summary": summary_res,
        "subtasks": [st.dict() if hasattr(st, 'dict') else st for st in subtasks_res.get("subtasks", [])]
    }

def classification_node(state: WorkflowState) -> Dict[str, Any]:
    """Classifies each subtask into: Work, Study, or Personal."""
    parser = JsonOutputParser(pydantic_object=ClassifiedOutput)
    
    prompt = PromptTemplate(
        template=(
            "Classify each of the following subtasks strictly into one of these categories: Work, Study, or Personal.\n\n"
            "Subtasks:\n{subtasks}\n\n"
            "{format_instructions}"
        ),
        input_variables=["subtasks"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    chain = prompt | llm | parser
    res = chain.invoke({"subtasks": state["subtasks"]})
    
    return {"subtasks": [st.dict() if hasattr(st, 'dict') else st for st in res.get("subtasks", [])]}

def prioritization_node(state: WorkflowState) -> Dict[str, Any]:
    """Assigns priority (High, Medium, Low) based on urgency and importance."""
    parser = JsonOutputParser(pydantic_object=PrioritizedOutput)
    
    prompt = PromptTemplate(
        template=(
            "You are an expert project manager. Assign a priority level (High, Medium, Low) to each subtask "
            "based on urgency and importance.\n\n"
            "Subtasks:\n{subtasks}\n\n"
            "{format_instructions}"
        ),
        input_variables=["subtasks"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    chain = prompt | llm | parser
    res = chain.invoke({"subtasks": state["subtasks"]})
    
    return {"subtasks": [st.dict() if hasattr(st, 'dict') else st for st in res.get("subtasks", [])]}

def smart_plan_node(state: WorkflowState) -> Dict[str, Any]:
    """Synthesizes all prioritized and categorized tasks into an actionable Smart Execution Plan."""
    prompt = PromptTemplate(
        template=(
            "You are an AI Productivity Coach.\n"
            "Review the summary and categorized/prioritized subtasks below and produce a structured Smart Plan.\n"
            "Organize the tasks by recommended execution sequence, highlight dependencies, and provide short execution tips.\n\n"
            "Overall Summary: {summary}\n"
            "Subtasks Data: {subtasks}\n\n"
            "Smart Plan Output (Markdown format):"
        ),
        input_variables=["summary", "subtasks"]
    )
    
    chain = prompt | llm
    res = chain.invoke({"summary": state["summary"], "subtasks": state["subtasks"]})
    
    return {"smart_plan": res.content}

# ---------------------------------------------------------------------------
# 3. Assemble LangGraph Workflow
# ---------------------------------------------------------------------------

workflow = StateGraph(WorkflowState)

workflow.add_node("summarize", summarization_node)
workflow.add_node("classify", classification_node)
workflow.add_node("prioritize", prioritization_node)
workflow.add_node("smart_plan", smart_plan_node)

workflow.add_edge(START, "summarize")
workflow.add_edge("summarize", "classify")
workflow.add_edge("classify", "prioritize")
workflow.add_edge("prioritize", "smart_plan")
workflow.add_edge("smart_plan", END)

planner_graph = workflow.compile()

# ---------------------------------------------------------------------------
# 4. Flask Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    default_input = (
        "I need to prepare a slide deck for the upcoming quarter review by Friday, "
        "read 2 chapters of the machine learning textbook for my class, buy groceries "
        "for dinner tonight, and send an email update to the team about project status."
    )

    if request.method == "POST":
        raw_input = request.form.get("task_input", "").strip()
        if raw_input:
            initial_state: WorkflowState = {
                "raw_input": raw_input,
                "summary": "",
                "subtasks": [],
                "smart_plan": ""
            }
            result = planner_graph.invoke(initial_state)

    return render_template("index.html", result=result, default_input=default_input)

if __name__ == "__main__":
    app.run(debug=True, port=5000)