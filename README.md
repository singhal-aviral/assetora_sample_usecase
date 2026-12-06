# Onboarding KYC Agent

The KYC / verification gate of SMSF & trust onboarding — Project 4 from the
Assetora ideas list, built as a tiny, honest demo.

Paste a trust deed → an **AI agent** extracts the entity, verifies the ABN,
fuzzy-matches names to uploaded IDs, screens for sanctions, and returns a
**pass / warn / fail KYC checklist** for a human to approve.

Uses **LangGraph** (a ReAct agent with tools) + **LangChain**. Works with
either a **Groq** or a **Gemini** API key — set one and go.

## Run it

```bash
cp .env.example .env     # paste ONE key: GROQ_API_KEY or GEMINI_API_KEY
./run.sh                 # → http://localhost:4455
```

- Groq key (free): https://console.groq.com/keys
- Gemini key (free tier): https://aistudio.google.com/app/apikey

First run makes a virtualenv and installs deps automatically. Then open
http://localhost:4455 and click **Load sample → Run**.

## How it works

Open **How it works →** in the app, or see `static/how-it-works.html`.
Short version — three steps:

1. **Extract** (LLM, structured output): messy deed text → clean JSON.
2. **Verify** (LangGraph ReAct agent): decides which of its tools to call —
   `abn_lookup`, `name_similarity`, `sanctions_screen`. Every call is shown
   in the UI as an "agent trace".
3. **Score** (LLM, structured output): findings → KYC checklist + verdict.

The ABN register and sanctions list are small Python dicts in `mock_data.py`
so the demo runs fully offline. In production those two tools become real API
calls — nothing else changes.

## Mock deeds for testing

`samples/` has two ready-made deeds, each as **both .txt and .pdf** so you can
test the drag-and-drop upload:

| File | What it shows |
|------|---------------|
| `smith_family_smsf.*` | Valid active ABN, but the deed's "Mary Elizabeth Smith" vs the ID's "Mary E. Smyth" trips a name-match flag |
| `jones_trust_reject.*` | Cancelled ABN **and** a sanctions hit (Ivan Petrov) → clear REJECT |

Tested end-to-end with Groq: the agent extracts the entity, calls its tools, and
both cases produce the expected verdicts.

## Model note

Default Groq model is **`openai/gpt-oss-120b`** (tool-calling capable). The free
tier has a tight ~8k tokens/minute cap, so the client is set with `max_retries`
to ride out the occasional 429 — a single run is comfortably under the limit;
firing several back-to-back may briefly rate-limit. Override with `GROQ_MODEL`
in `.env` (e.g. `openai/gpt-oss-20b`).

## The sample is rigged

The sample deed (Smith Family Super Fund) hides a name mismatch
(`Mary Elizabeth Smith` on the deed vs `Mary E. Smyth` on the ID) so you can
see the agent catch it. Try changing the ABN to `12345678901` (a *cancelled*
fund) or renaming a member to `Ivan Petrov` to watch the verdict flip to
REJECT.

## Deploy it (so others can test)

This is a Python/FastAPI backend, so GitHub Pages (static only) won't run it.
Deploy from this repo to **Render** (free tier) — a `render.yaml` is included:

1. Sign in at https://render.com with GitHub.
2. **New +** → **Blueprint** → pick `assetora_sample_usecase`.
3. Render reads `render.yaml`. Click **Apply**.
4. In the service's **Environment**, add `GROQ_API_KEY` = your Groq key
   (from https://console.groq.com/keys). Save — it redeploys.
5. Open the `…onrender.com` URL. Share it; testers click **Load sample case → Run**.

Build: `pip install -r requirements.txt` · Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
Note: the free Groq tier is ~8k tokens/min, so many simultaneous testers may hit
rate limits. Free Render instances also sleep when idle (first hit is slow).

## Branding

The UI copies Assetora's design language pulled live from assetora.com — forest
green `#102b22`, mint `#45d37f`, periwinkle `#7362eb`, **Chillax** headings +
**Switzer** body, plus a matching mint favicon. The logo is rebuilt as a clean
Chillax wordmark + growth mark.

**Want the real logo?** Save Assetora's logo as `static/assetora-logo.png` —
the header picks it up automatically and replaces the built-in lockup. (Their
site embeds it as an inline data-image, so it couldn't be auto-extracted.)

## Files

| File | Role |
|------|------|
| `app.py` | FastAPI server on port 4455 |
| `agent.py` | model picker + 3-step pipeline + the agent's tools |
| `mock_data.py` | fake ABN register, sanctions list, sample deed |
| `static/index.html` | the UI |
| `static/how-it-works.html` | the explainer |
| `run.sh` | venv + install + run |
