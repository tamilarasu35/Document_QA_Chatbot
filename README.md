# DocQA - Document Q&A with Citations

## Setup

1. Create and activate a Python 3.11+ virtual environment.
2. Install dependencies from `requirements.txt`.
3. Copy `.env.example` to `.env` and fill in your API keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`).

## Running the App

1. Start the FastAPI backend (port `8000`):
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
2. Serve the Stitch HTML frontend on its own port (`3000`):
   ```bash
   python -m http.server 3000 --directory frontend
   ```
   Open `http://localhost:3000` in your browser.
3. Optional Streamlit fallback UI:
   ```bash
   streamlit run ui/streamlit_app.py
   ```
