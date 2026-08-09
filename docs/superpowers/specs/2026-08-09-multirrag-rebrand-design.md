# multiRAG Rebrand Design

Date: 2026-08-09

## Goal

Rebrand the project formerly known as OmniRAG-Engine / projectrag into **multiRAG**.
The rebrand is consistent across the whole repository, resets git history, and ships
with a rewritten README plus a small set of low-risk code fixes.

## Scope

Approach A: rename everything + fix the six flagged bugs. No package restructure,
no CLI, no tests. `data/`, `faiss_store/`, and notebook content are untouched.

## 1. Naming and branding

| Location | Change |
|---|---|
| Project folder | `OmniRAG-Engine` -> `multiRAG` |
| `pyproject.toml` | `name = "multirag"`, real description (not "Add your description here") |
| `main.py` | prints "Hello from multirag!" |
| `notebook/pdf_loader.ipynb` | kernel `display_name` and `name` -> `multirag` |
| README | full rewrite, no emojis (see section 4) |

## 2. Code fixes

1. **`src/search.py`** — honor the `llm_model` constructor param when building the
   `ChatOllama` client instead of hardcoding `gemma2:2b`. Default the param to
   `gemma2:2b` so it matches the README.
2. **`app.py`** — remove the redundant `build_from_documents()` followed by
   `load()`; build then query directly.
3. **Double embedding model** — `FaissVectorStore` passes its already-loaded
   `SentenceTransformer` model into `EmbeddingPipeline` so only one model is loaded
   in memory.
4. **`src/data_loader.py`** — add `.xls` to the Excel glob alongside `.xlsx`.
5. **Imports** — replace the `sys.path.append` hack in `app.py` and the mixed
   absolute/fallback imports in `src/search.py` / `src/vectorstore.py` with clean
   package-relative imports (running from project root).
6. **Dependencies** — in `pyproject.toml` (source of truth) and `requirements.txt`:
   - fix `text_splitter` -> `langchain-text-splitters`
   - drop typo `langgraph3.13`
   - add missing `langchain-ollama` and `python-dotenv` (both are imported)

## 3. Git reset

Delete `.git`, then `git init` fresh. Do not set a remote until the user provides
the new repository URL.

## 4. README rewrite

Improve the README (user explicitly asked). It must:
- Use the multiRAG branding throughout
- Contain no emojis
- Be product-grade: clear tagline, accurate architecture/tech-stack section,
  corrected model references (`gemma2:2b`), corrected project structure tree
  (no `ProjectRAG/` label), polished setup/usage instructions
- Document supported file formats (PDF, TXT, CSV, Excel incl. `.xls`, Word, JSON)

## Out of scope

- Restructuring into a proper installable package
- CLI entry point, tests
- Changing notebook cell content
- Deleting or migrating `data/` and `faiss_store/` contents

## Acceptance criteria

- No reference to `projectrag`, `ProjectRAG`, or `OmniRAG` remains in the repo
  (verified via grep over tracked files, excluding `uv.lock`).
- `python app.py` runs without the `sys.path.append` hack (needs Ollama + model).
- `pyproject.toml` declares every dependency imported by `src/` and `app.py`.
- Git history starts fresh; README contains no emojis.
