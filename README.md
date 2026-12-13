# LinkedIn Post Generator

A Streamlit app that drafts a LinkedIn post with Gemini and Tavily, then pauses for a human to approve it or request a revision.

## Setup

From the project directory, create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a `.env` file in the project directory:

```text
Gemini_API_KEY=your-gemini-api-key
TAVILY_API_KEY=your-tavily-api-key
```

The writer defaults to `gemini-3.5-flash-lite`. To choose another Gemini model, optionally add:

```text
GEMINI_MODEL=your-model-id
```

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Enter a topic and select **Generate and review**. The app shows the draft and pauses for your decision:

- **Approve** to finish the workflow.
- **Request revision** and provide feedback to generate an improved draft.

The workflow allows up to three human review rounds. Progress messages appear in the terminal running Streamlit. The checkpoint is stored in memory, so keep the app running while you review the draft.

## AI reviewer

The AI reviewer implementation is commented out. Human approval and feedback are the only review steps, so a Groq API key is not required. The optional Groq dependency remains in `requirements.txt` for when that code is re-enabled.
