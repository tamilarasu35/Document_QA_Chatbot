AGENTS.md: Standing Rules for Document QA Chatbot

Repository: https://github.com/tamilarasu35/Document_QA_Chatbot.git

These rules apply to every task in this repository. Read this file before starting any phase.

1. Scope
Implement only the phase you were given. Do not build features from later phases.
Do not add features, dependencies, refactors, or files that the phase does not ask for.
Do not delete existing files without stating it in your report first.
2. Before you start
Inspect the repository state (git status, existing files) before making changes.
If something in the phase prompt is ambiguous, choose the simplest option that matches the prompt and note the choice in your report.
3. Testing
Every phase must include tests. Run pytest tests/ -v and confirm all tests pass before committing.
Tests must never call a real API (OpenAI, Anthropic, or any network service). Use fake or mocked embeddings and LLM clients.
Do not delete or weaken a test to make it pass. If a test itself is wrong, fix it and explain why in the commit message.
Run ruff check . from Phase 8 onward and keep it clean.
4. Secrets and configuration
Never commit API keys, .env, or files in data/.
Every new setting goes into .env.example and is read in app/config.py with a default. No hardcoded keys, paths, or model names in other modules.
5. Code quality
Python 3.11 or newer, with type hints on all public functions.
Keep modules inside the structure defined in Phase 0 (app/, ui/, eval/, tests/).
Errors shown to API clients must be safe messages. Never return a stack trace to a client; log the full traceback on the server.
6. Git workflow (required after every phase)
git add -A
git commit -m "<Phase name exactly as given in the prompt>"
git push origin main
If the push fails (authentication, branch name, conflicts), stop and report the exact error. Do not force-push.
7. Frontend
When a provided frontend is integrated (Phase 7), keep its design and component structure. Change the backend response shape or add an adapter in the client layer instead.
8. Final report (every phase)

End each phase with a short report containing:

Files created or changed
Test command run and the pass count
Commit message and the pushed commit hash
Anything not completed, with the reason