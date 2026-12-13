import os
import time
import uuid
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_tavily import TavilySearch
from dotenv import load_dotenv
load_dotenv()
search_tool = TavilySearch(api_key=os.environ.get("TAVILY_API_KEY"),max_results=3)    
tools=[
    search_tool
]
write_llm = ChatGoogleGenerativeAI(
    model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    google_api_key=os.environ.get("Gemini_API_KEY"),
    temperature=0.6,
    request_timeout=60,
    retries=1,
)
write_llm_with_tools=write_llm.bind_tools(tools)
# Optional AI reviewer, disabled so the human makes the approval decision.
# from langchain_groq import ChatGroq
#
# reviewer_llm = ChatGroq(
#     model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"),
#     groq_api_key=os.environ.get("GROQ_API_KEY"),
#     reasoning_format="hidden",
#     temperature=0.1,
# )

class State(TypedDict):
    topic: str
    messages: Annotated[list, add_messages]
    draft: str
    review_feedback: str
    is_approved: bool
    attempt: int
    run_id: str


def log_progress(state: State, message: str) -> None:
    print(f"[workflow:{state['run_id']}] {message}", flush=True)


WRITER_SYSTEM_PROMPT = """You are a helpful assistant that writes content based on the topic provided.
You will be given a topic and you should generate a draft of content based on that topic.you should also use the TavilySearch tool to gather relevant information about the topic before generating the draft.
You should use the information gathered from the TavilySearch tool to inform your writing and ensure that the content is accurate and relevant.
You should also ensure that the content is well-structured, clear, and engaging for the reader.
Please provide the draft in a clear and organized manner, with appropriate headings and subheadings if necessary. 
"""

# Optional AI reviewer prompt; currently unused.
# REVIEWER_SYSTEM_PROMPT = """You are a strict reviewer for LinkedIn post drafts.
#
# Judge whether the post is publish-ready. Evaluate it against these criteria:
# 1. Strong hook in the first line.
# 2. One clear, valuable takeaway.
# 3. Easy to skim, using short paragraphs.
# 4. Roughly 150-200 words.
# 5. Ends with an engaging question or call to action.
# 6. Professional but human tone, not corporate or robotic.
# 7. No hashtags.
#
# Respond in exactly this format:
# VERDICT: APPROVED or REJECTED
# FEEDBACK: One short paragraph explaining why.
#
# Be strict but fair. Approve only if the post genuinely meets most criteria. If rejected, give
# actionable suggestions. Do not rewrite the post or add anything outside the required format.
# """


def write_content(state: State) -> State:
    """Generates a draft of content based on the topic provided in the state."""
    attempt = state.get("attempt", 0) + 1
    topic = state["topic"]
    log_progress(state, f"Draft attempt {attempt} started")
    previous_feedback = state.get("review_feedback", "")
    if attempt == 1:
        user_message = (
            f"Write a LinkedIn post about this topic: '{topic}'. "
            "Use the TavilySearch tool to research it before drafting."
        )
    else:
        user_message = (
            f"Revise this draft about '{topic}' using the review feedback.\n"
            f"Previous draft:\n{state.get('draft', '')}\n"
            f"Review feedback:\n{previous_feedback}\n"
            "Use the TavilySearch tool to verify relevant facts."
        )
    messages = [("system", WRITER_SYSTEM_PROMPT), ("user", user_message)]
    log_progress(state, "Calling Gemini writer")
    request_started = time.monotonic()
    response = write_llm_with_tools.invoke(messages)
    log_progress(
        state,
        f"Gemini responded in {time.monotonic() - request_started:.1f}s "
        f"with {len(response.tool_calls)} tool call(s)",
    )

    for tool_round in range(5):
        if not response.tool_calls:
            break
        log_progress(state, f"Running Tavily tool call round {tool_round + 1}")
        tool_result = tool_node.invoke({"messages": [response]})
        messages.extend([response, *tool_result["messages"]])
        log_progress(state, "Tavily finished; resuming Gemini writer")
        request_started = time.monotonic()
        response = write_llm_with_tools.invoke(messages)
        log_progress(
            state,
            f"Gemini responded in {time.monotonic() - request_started:.1f}s "
            f"with {len(response.tool_calls)} tool call(s)",
        )
    else:
        if response.tool_calls:
            raise RuntimeError("Writer exceeded the maximum number of Tavily tool calls.")

    draft = str(response.text).strip()
    if not draft:
        raise ValueError("Writer returned no text for the draft.")
    state["draft"] = draft
    log_progress(state, f"Draft attempt {attempt} finished ({len(draft)} characters)")
    return state


tool_node=ToolNode(tools)


# Optional AI reviewer node; uncomment with its model setup to enable.
# def reviewer_node(state: State) -> State:
#     log_progress(state, "Calling Groq reviewer")
#     messages = [
#         ("system", REVIEWER_SYSTEM_PROMPT),
#         ("user", f"Please review the following draft:\n\n{state['draft']}"),
#     ]
#     response = reviewer_llm.invoke(messages)
#     review = str(response.text).strip()
#     if not review:
#         raise ValueError("AI reviewer returned no text feedback.")
#
#     lines = review.splitlines()
#     if len(lines) < 2:
#         raise ValueError("AI reviewer response must contain VERDICT and FEEDBACK lines.")
#
#     verdict_label, verdict_separator, verdict = lines[0].partition(":")
#     feedback_label, feedback_separator, feedback_text = lines[1].partition(":")
#     if (
#         not verdict_separator
#         or verdict_label.strip() != "VERDICT"
#         or not feedback_separator
#         or feedback_label.strip() != "FEEDBACK"
#     ):
#         raise ValueError("AI reviewer response must use the VERDICT/FEEDBACK format.")
#
#     verdict = verdict.strip().upper()
#     if verdict not in {"APPROVED", "REJECTED"}:
#         raise ValueError(f"AI reviewer returned an invalid verdict: {verdict!r}.")
#     feedback = "\n".join([feedback_text.strip(), *lines[2:]]).strip()
#     state["review_feedback"] = feedback
#     log_progress(state, f"AI reviewer verdict: {verdict}")
#     return state


def human_reviewer_node(state: State) -> State:
    """Pauses the graph until the user approves or requests a revision."""
    log_progress(state, "Waiting for human approval or revision feedback")
    decision = interrupt(
        {
            "draft": state["draft"],
            "review_feedback": state.get("review_feedback", ""),
            "attempt": state.get("attempt", 0) + 1,
        }
    )
    if not isinstance(decision, dict) or not isinstance(decision.get("approved"), bool):
        raise ValueError("Human review must provide an approved decision.")

    approved = decision["approved"]
    feedback = decision.get("feedback", "")
    if not isinstance(feedback, str):
        raise TypeError("Human review feedback must be text.")
    if not approved and not feedback.strip():
        raise ValueError("Please provide feedback when requesting a revision.")

    state["is_approved"] = approved
    if not approved:
        state["review_feedback"] = feedback.strip()
    state["attempt"] = state.get("attempt", 0) + 1
    log_progress(
        state,
        f"Human review {state['attempt']}: {'APPROVED' if approved else 'REVISION REQUESTED'}",
    )
    return state

def route_after_review(state: State) -> str:
    """Stops after approval or three reviews; otherwise sends the draft for revision."""
    if state.get("is_approved", False) or state.get("attempt", 0) >= 3:
        log_progress(state, "Ending review loop")
        return "finish"
    log_progress(state, "Sending draft back for revision")
    return "revise"


graph = StateGraph(State)
graph.add_node("write_content", write_content)
graph.add_node("human_review", human_reviewer_node)
# Optional AI-review stage, placed before the human decision:
# graph.add_node("ai_review", reviewer_node)
graph.add_edge(START, "write_content")
# Replace the direct edge below with these edges to enable AI review:
# graph.add_edge("write_content", "ai_review")
# graph.add_edge("ai_review", "human_review")
graph.add_edge("write_content", "human_review")
graph.add_conditional_edges(
    "human_review",
    route_after_review,
    {"revise": "write_content", "finish": END},
)
checkpoint_saver = MemorySaver()
linkedin_post_graph = graph.compile(checkpointer=checkpoint_saver)


def create_linkedin_post(topic: str, run_id: str | None = None) -> State:
    """Runs the writer and reviewer loop for a LinkedIn post topic."""
    run_id = run_id or uuid.uuid4().hex[:8]
    print(f"[workflow:{run_id}] Starting LinkedIn post workflow", flush=True)
    initial_state: State = {
        "topic": topic,
        "messages": [],
        "draft": "",
        "review_feedback": "",
        "is_approved": False,
        "attempt": 0,
        "run_id": run_id,
    }
    config = {"configurable": {"thread_id": run_id}}
    result = linkedin_post_graph.invoke(initial_state, config=config)
    log_progress(result, "LinkedIn post workflow completed")
    return result


def resume_linkedin_post(run_id: str, approved: bool, feedback: str = "") -> State:
    """Resumes the workflow with the user's approval or revision feedback."""
    print(f"[workflow:{run_id}] Resuming after human review", flush=True)
    config = {"configurable": {"thread_id": run_id}}
    decision = {"approved": approved, "feedback": feedback}
    result = linkedin_post_graph.invoke(Command(resume=decision), config=config)
    log_progress(result, "Workflow paused again or completed after human review")
    return result

