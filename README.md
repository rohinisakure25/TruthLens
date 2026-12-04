# TruthLens

**Agentic RAG pipeline for automated video claim verification.**

Give TruthLens a YouTube URL. It transcribes the speech, extracts the factual claims, checks each claim against evidence, and returns a **0–100 credibility score** with a verdict and sources for every claim.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-workflow-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-orange)

<!-- Add a screenshot of the /docs page showing a real response here:
![Demo](docs/demo.png) -->

## Why this exists

Short videos spread claims faster than anyone can check them. TruthLens automates the first pass: it pulls out the checkable claims and puts evidence next to each one, so a human reviewer starts with sources instead of a blank page. It is a **first-pass aid, not a final verdict**.

## How it works

```mermaid
flowchart TD
    A["POST /api/v1/analyze<br/>YouTube URL"] --> B["Ingestion<br/>yt-dlp + ffmpeg chunks<br/>Groq Whisper transcription"]
    B --> C["Extraction<br/>Llama 3.1 8B extracts claims<br/>and search queries"]
    C --> D["Retrieval (per claim)<br/>Gemini embedding to ChromaDB"]
    D -->|"similarity >= 0.85"| E["Reuse cached evidence"]
    D -->|"otherwise"| F["Tavily live web search<br/>then cache the result"]
    E --> G["Verification (per claim)<br/>Llama 3.1 8B: True / False / Unverified"]
    F --> G
    G --> H["Scoring<br/>0-100 credibility score + report"]
    B -. "error" .-> X(["END: HTTP 500 with message"])
    C -. "error" .-> X
    D -. "error" .-> X
```

The workflow is a LangGraph `StateGraph` with four nodes that share one typed state (`app/graph/state.py`).

| Stage | What happens | Details |
|---|---|---|
| **Ingestion** | Download audio and transcribe | `yt-dlp` downloads the audio, `ffmpeg` splits it into 10-minute chunks, and up to 3 chunks are transcribed in parallel with Groq `whisper-large-v3`. Chunks are merged back in order. |
| **Extraction** | Find the checkable claims | Groq `llama-3.1-8b-instant` in JSON mode (temperature 0.1). Each claim is rewritten to stand on its own, and a keyword search query is generated for it. Opinions and filler are ignored. |
| **Retrieval** | Find evidence for each claim | The search query is embedded with `gemini-embedding-001` (768 dimensions) and looked up in ChromaDB (cosine similarity, top 3). If the best match scores **0.85 or higher**, the cached evidence is reused. Otherwise Tavily searches the web (advanced depth, 3 results) and the new evidence is saved to ChromaDB for next time. |
| **Verification** | Judge each claim | `llama-3.1-8b-instant`, JSON mode, temperature 0. It returns `True`, `False` or `Unverified` with a short explanation. A claim with no evidence is marked `Unverified` without calling the model. |
| **Scoring** | Combine into one score | See below. Pure Python, no API calls. |

### Checking the AI's output

The model's reply is not trusted blindly (`app/services/scoring.py`):

- A verdict outside `True / False / Unverified` becomes `Unverified`.
- Cited sources are kept only if they appear in the evidence that was given to the model, so a made-up URL can never be cited.

### How the credibility score works

Each claim gets a weight, and the score is the average weight times 100, rounded to one decimal.

| Verdict | Weight |
|---|---|
| True | 1.0 |
| False | 0.0 |
| Unverified | 0.5 (neutral: "could not tell") |

| Score | Rating |
|---|---|
| 85 and above | Highly Trustworthy |
| 60 to 84.9 | Mostly Verifiable (Proceed with Caution) |
| 35 to 59.9 | Low Credibility / Misleading Contexts |
| below 35 | Highly Deceptive / Dangerous Information |

Example: two True, one False and one Unverified give (1 + 1 + 0 + 0.5) / 4 = 62.5.
If no claims are found, the report returns a score of 0 with the rating `Unknown`.

### Error handling

Each node catches its own exceptions and writes a message to `state["error"]`. After the ingestion, extraction and retrieval nodes, a conditional edge calls `route_on_error` (`app/graph/routing.py`):

- error present: route to `END`, and the API returns HTTP 500 with the message
- no error: continue to the next node

The same state always takes the same route, which makes the behaviour predictable and easy to test.

Smaller failures degrade gracefully inside the services instead of stopping the run: a failed web search gives empty evidence (the claim becomes `Unverified`), and a failed model call for one claim also gives `Unverified`. There are **no automatic retries yet** (see Future improvements).

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/analyze` | Analyze a video URL |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive Swagger UI |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"video_url": "https://www.youtube.com/watch?v=VIDEO_ID"}'
```

Response shape (values below are illustrative):

```json
{
  "summary": {
    "credibility_score": 62.5,
    "rating": "Mostly Verifiable (Proceed with Caution)",
    "total_claims_checked": 4,
    "breakdown": { "True": 2, "False": 1, "Unverified": 1 },
    "total_unique_sources_cited": 3,
    "verdict_justification": "...",
    "sourcing_traces": { "<claim text>": "database | web_fallback | error_fallback" }
  },
  "detailed_audits": [
    {
      "claim": "...",
      "verdict": "True",
      "explanation": "...",
      "sources": ["https://..."]
    }
  ]
}
```

`sourcing_traces` shows where each claim's evidence came from: the ChromaDB cache (`database`), live search (`web_fallback`), or `error_fallback` when retrieval failed.

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.12 |
| API | FastAPI, Pydantic, Uvicorn |
| Orchestration | LangGraph |
| Speech to text | Groq Whisper (`whisper-large-v3`) |
| LLM | Groq Llama (`llama-3.1-8b-instant`) |
| Embeddings | Google Gemini (`gemini-embedding-001`, 768 dimensions) |
| Vector store | ChromaDB (persistent, cosine similarity) |
| Web search | Tavily |
| Media | yt-dlp, ffmpeg |
| Tooling | uv, ruff, pytest, GitHub Actions |

## Getting started

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), [ffmpeg](https://ffmpeg.org/) on your PATH, and API keys for Groq, Tavily and Google AI Studio.

```bash
git clone https://github.com/rohinisakure25/TruthLens.git
cd TruthLens

uv sync
cp .env.example .env        # Windows: copy .env.example .env
# open .env and add your three API keys

uv run uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs and try `POST /api/v1/analyze`.

Notes:
- Analysis takes a while for long videos, because audio is downloaded and transcribed first.
- Some networks are blocked by YouTube. If a download fails, you can place a `youtube_cookies.txt` file in `tmp/secrets/` and it will be used.
- Run one analysis at a time. Requests share the same temporary audio folder.

## Tests and CI

```bash
uv run pytest
```

The tests run offline with no API keys. They cover the scoring rules and rating boundaries, the error-routing rule, validation of model output, and cleanup of temporary audio files. GitHub Actions runs ruff, the tests, and a boot check of the API on every push and pull request.

## Project structure

```
TruthLens/
├── app/
│   ├── main.py              # FastAPI app
│   ├── api/                 # /health and /api/v1/analyze
│   ├── core/                # settings (env vars) and logging
│   ├── graph/
│   │   ├── workflow.py      # LangGraph nodes and edges
│   │   ├── routing.py       # error routing rule
│   │   ├── state.py         # shared typed state
│   │   └── nodes/           # ingestion, extraction, retrieval, verification
│   ├── services/            # youtube, transcript, claim, rag, search, verification, scoring
│   ├── db/                  # Gemini embeddings and ChromaDB client
│   └── schemas/             # request and response models
├── tests/
├── .github/workflows/ci.yml
├── .env.example
└── pyproject.toml
```

## Evaluation

TruthLens has not been formally evaluated yet. The unit tests check the logic around the model (scoring, routing, validation), but not how accurate the verdicts are. A labelled test set of claims, with metrics such as verdict accuracy and RAGAS faithfulness, is the next step.

## Limitations

- **Small model.** Both claim extraction and verification use an 8B model, so verdicts can be wrong.
- **Spoken content only.** On-screen text and visuals are not analysed.
- **The ChromaDB store is a cache, not a knowledge base.** The first check of any claim always goes to the web. A cache hit depends on how similar the search queries are, so a near-duplicate claim that differs in one key detail (a number or a negation) could reuse the wrong evidence.
- **Long videos.** The whole transcript goes into one prompt. If extraction fails or finds nothing, the report shows a score of 0 and the rating `Unknown`, not an error.
- **Speed.** Claims are retrieved and verified one at a time, so time grows with the number of claims.
- **No retries.** A failure in the first three stages ends the run.
- **Neutral score for unknowns.** Unverified claims count as 0.5, so a video where nothing could be checked scores 50.

## Future improvements

- Retries with backoff for transient API failures
- Process claims in parallel
- A labelled evaluation set and automatic RAGAS evaluation in CI
- Hybrid retrieval (keyword and vector) with reranking
- Claim timestamps (an extraction method already exists in `ClaimService`)
- A separate temporary folder per request, and a Docker setup

## Author

**Rohini Sakure**, B.E. Artificial Intelligence & Data Science, Dr. D. Y. Patil Institute of Technology, Pune
[LinkedIn](https://www.linkedin.com/in/rohini-sakure-09453930b/)
