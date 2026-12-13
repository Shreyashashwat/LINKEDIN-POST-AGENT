import os
import time
import uuid
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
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
reviewer_llm= ChatGroq(
    model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"),
    groq_api_key=os.environ.get("GROQ_API_KEY"),
    reasoning_format="hidden",
    temperature=0.1,
)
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
REVIEWER_SYSTEM_PROMPT = """You are a strict reviewer for LinkedIn post drafts.

Judge whether the post is publish-ready. Evaluate it against these criteria:
1. Strong hook in the first line.
2. One clear, valuable takeaway.
3. Easy to skim, using short paragraphs.
4. Roughly 150-200 words.
5. Ends with an engaging question or call to action.
6. Professional but human tone, not corporate or robotic.
7. No hashtags.

Respond in exactly this format:
VERDICT: APPROVED or REJECTED
FEEDBACK: One short paragraph explaining why.

Be strict but fair. Approve only if the post genuinely meets most criteria. If rejected, give
actionable suggestions. Do not rewrite the post or add anything outside the required format.
"""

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


def reviewer_node(state: State) -> State:
    """Evaluates the draft of content and provides feedback."""
    draft = state["draft"]
    log_progress(state, "Calling Groq reviewer")
    messages = [
        ("system", REVIEWER_SYSTEM_PROMPT),
        ("user", f"Please review the following draft:\n\n{draft}"),
    ]
    response = reviewer_llm.invoke(messages)
    review_feedback = str(response.text).strip()
    if not review_feedback:
        raise ValueError("Reviewer returned no text feedback.")

    lines = review_feedback.strip().splitlines()
    if len(lines) < 2:
        raise ValueError("Reviewer response must contain VERDICT and FEEDBACK lines.")

    verdict_label, separator, verdict = lines[0].partition(":")
    feedback_label, feedback_separator, first_feedback_line = lines[1].partition(":")
    if (
        not separator
        or verdict_label.strip() != "VERDICT"
        or not feedback_separator
        or feedback_label.strip() != "FEEDBACK"
    ):
        raise ValueError("Reviewer response must use the required VERDICT/FEEDBACK format.")

    verdict = verdict.strip().upper()
    if verdict not in {"APPROVED", "REJECTED"}:
        raise ValueError(f"Reviewer returned an invalid verdict: {verdict!r}.")
    feedback = "\n".join([first_feedback_line.strip(), *lines[2:]]).strip()

    state["review_feedback"] = feedback
    state["is_approved"] = verdict == "APPROVED"
    state["attempt"] = state.get("attempt", 0) + 1
    log_progress(state, f"Review {state['attempt']} finished: {verdict}")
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
graph.add_node("review", reviewer_node)
graph.add_edge(START, "write_content")
graph.add_edge("write_content", "review")
graph.add_conditional_edges(
    "review",
    route_after_review,
    {"revise": "write_content", "finish": END},
)
linkedin_post_graph = graph.compile()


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
    result = linkedin_post_graph.invoke(initial_state)
    log_progress(result, "LinkedIn post workflow completed")
    return result

