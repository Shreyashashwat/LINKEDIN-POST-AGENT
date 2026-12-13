import os
import uuid

import streamlit as st
from dotenv import load_dotenv

print(f"[ui pid={os.getpid()}] Streamlit script started", flush=True)
load_dotenv()
print("[ui] Environment file loaded", flush=True)

st.set_page_config(page_title="LinkedIn Post Reviewer", page_icon="✍️")
st.title("LinkedIn Post Reviewer")
st.write("Enter a topic to draft a LinkedIn post and review it for publish-readiness.")
print("[ui] Main page rendered", flush=True)

with st.form("post_form"):
    topic = st.text_area(
        "Post topic",
        placeholder="For example: lessons learned while adopting AI tools",
        max_chars=500,
    )
    submitted = st.form_submit_button("Generate and review", type="primary")

if submitted:
    run_id = uuid.uuid4().hex[:8]
    print(f"[ui pid={os.getpid()} run={run_id}] Generate and review submitted", flush=True)
    if not topic.strip():
        print("[ui] Stopped: topic is empty", flush=True)
        st.warning("Enter a topic before generating a post.")
    else:
        required_keys = ("Gemini_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY")
        missing_keys = [key for key in required_keys if not os.environ.get(key)]
        if missing_keys:
            print(f"[ui] Stopped: missing environment keys {missing_keys}", flush=True)
            st.error(
                "Add these keys to your .env file before running the workflow: "
                + ", ".join(missing_keys)
            )
        else:
            try:
                print("[ui] Importing workflow", flush=True)
                from iterative_tools import create_linkedin_post
                from langchain_google_genai.chat_models import GoogleAPIError
                from groq import NotFoundError as GroqNotFoundError
            except ImportError as exc:
                print(f"[ui] Workflow import failed: {exc}", flush=True)
                st.error(f"Could not load the workflow dependencies: {exc}")
                st.info("Install the packages listed in requirements.txt, then restart the app.")
            else:
                print(
                    f"[ui pid={os.getpid()} run={run_id}] Workflow imported; starting generation",
                    flush=True,
                )
                with st.spinner("Writing and reviewing your post..."):
                    try:
                        result = create_linkedin_post(topic.strip(), run_id=run_id)
                    except GoogleAPIError as exc:
                        print(
                            f"[ui pid={os.getpid()} run={run_id}] Gemini API request failed",
                            flush=True,
                        )
                        if "504" in str(exc) or "DEADLINE_EXCEEDED" in str(exc):
                            st.error(
                                "Gemini did not finish before its server deadline (504). "
                                "Please retry in a moment."
                            )
                            st.info(
                                "The app now defaults to Gemini Flash-Lite. If you set "
                                "GEMINI_MODEL in .env, remove it or set it to "
                                "gemini-3.5-flash-lite."
                            )
                        else:
                            st.error(f"Gemini API request failed: {exc}")
                        st.stop()
                    except GroqNotFoundError:
                        print(
                            f"[ui pid={os.getpid()} run={run_id}] Groq rejected the configured model",
                            flush=True,
                        )
                        st.error("Groq could not find or grant access to the reviewer model.")
                        st.info(
                            "The default is now openai/gpt-oss-20b. If GROQ_MODEL is set in "
                            ".env, remove it or set it to openai/gpt-oss-20b."
                        )
                        st.stop()
                print(
                    f"[ui pid={os.getpid()} run={run_id}] Workflow finished; displaying result",
                    flush=True,
                )

                if result["is_approved"]:
                    st.success("Approved for publishing")
                else:
                    st.warning("Not approved yet")

                st.text_area("Draft", value=result["draft"], height=280)
                st.text_area(
                    "Reviewer feedback",
                    value=result["review_feedback"],
                    height=120,
                )
                st.caption(f"Reviews completed: {result['attempt']}")
