import os
import uuid

import streamlit as st
from dotenv import load_dotenv

print(f"[ui pid={os.getpid()}] Streamlit script started", flush=True)
load_dotenv()

st.set_page_config(page_title="LinkedIn Post Reviewer", page_icon="✍️")
st.title("LinkedIn Post Reviewer")
st.write("Generate a draft, review the AI feedback, then approve it or request a revision.")


def load_workflow():
    try:
        from iterative_tools import create_linkedin_post, resume_linkedin_post
        from langchain_google_genai.chat_models import GoogleAPIError
    except ImportError as exc:
        st.error(f"Could not load the workflow dependencies: {exc}")
        st.info("Install the packages listed in requirements.txt, then restart the app.")
        return None

    return create_linkedin_post, resume_linkedin_post, GoogleAPIError


def run_workflow(action, spinner_message):
    workflow_api = load_workflow()
    if workflow_api is None:
        return None

    create_linkedin_post, resume_linkedin_post, GoogleAPIError = workflow_api
    try:
        with st.spinner(spinner_message):
            return action(create_linkedin_post, resume_linkedin_post)
    except GoogleAPIError as exc:
        if "504" in str(exc) or "DEADLINE_EXCEEDED" in str(exc):
            st.error("Gemini did not finish before its server deadline (504). Please retry.")
            st.info("The default writer is Gemini Flash-Lite. Check the GEMINI_MODEL override if set.")
        else:
            st.error(f"Gemini API request failed: {exc}")
        return None
    except ValueError as exc:
        st.error(f"The workflow returned an invalid response: {exc}")
        return None


with st.form("post_form"):
    topic = st.text_area(
        "Post topic",
        placeholder="For example: lessons learned while adopting AI tools",
        max_chars=500,
    )
    submitted = st.form_submit_button("Generate and review", type="primary")

if submitted:
    if not topic.strip():
        st.warning("Enter a topic before generating a post.")
    else:
        required_keys = ("Gemini_API_KEY", "TAVILY_API_KEY")
        missing_keys = [key for key in required_keys if not os.environ.get(key)]
        if missing_keys:
            st.error(
                "Add these keys to your .env file before running the workflow: "
                + ", ".join(missing_keys)
            )
        else:
            run_id = uuid.uuid4().hex[:8]
            st.session_state["workflow_state"] = None
            st.session_state["workflow_topic"] = topic.strip()
            st.session_state["workflow_run_id"] = run_id
            print(f"[ui pid={os.getpid()} run={run_id}] Starting workflow", flush=True)
            result = run_workflow(
                lambda create, resume: create(topic.strip(), run_id=run_id),
                "Writing your post...",
            )
            if result is not None:
                st.session_state["workflow_state"] = result
                st.rerun()

workflow_state = st.session_state.get("workflow_state")
if workflow_state:
    pending_interrupts = workflow_state.get("__interrupt__", ())

    st.subheader("Draft")
    st.text_area(
        "LinkedIn post",
        value=workflow_state["draft"],
        height=280,
        disabled=True,
    )
    if pending_interrupts:
        pending = pending_interrupts[0].value
        st.subheader("Your decision")
        st.caption(
            f"Human review {pending['attempt']} of 3. Approve the post or request a revision."
        )
        with st.form(f"human_review_{st.session_state['workflow_run_id']}_{pending['attempt']}"):
            feedback = st.text_area(
                "Feedback for the writer (required when requesting a revision)",
                key=f"human_feedback_{st.session_state['workflow_run_id']}_{pending['attempt']}",
            )
            approve_clicked = st.form_submit_button("Approve")
            reject_clicked = st.form_submit_button("Request revision")

        if approve_clicked or reject_clicked:
            if reject_clicked and not feedback.strip():
                st.warning("Add feedback before requesting a revision.")
            else:
                run_id = st.session_state["workflow_run_id"]
                result = run_workflow(
                    lambda create, resume: resume(
                        run_id,
                        approved=approve_clicked,
                        feedback=feedback.strip(),
                    ),
                    "Saving your decision and continuing the workflow...",
                )
                if result is not None:
                    st.session_state["workflow_state"] = result
                    st.rerun()
    elif workflow_state.get("is_approved"):
        st.success("You approved this post for publishing.")
    else:
        st.warning("The post reached the three-review limit without human approval.")
