# YouTube to Discord: LangGraph pipeline that turns YouTube transcripts into reviewed post drafts

This Python pipeline watches a list of YouTube channels, pulls the transcripts of new videos, and uses an LLM workflow built with LangGraph to pick out non-obvious ideas, score them, and write a short LinkedIn-style draft. Drafts that pass every check are sent to a Discord channel through a webhook for a person to review. It uses Groq (Llama 3.3 70B) with Gemini 2.0 Flash as a fallback, Pydantic for structured LLM output, SQLite through SQLModel for state, and runs every six hours on GitHub Actions.

**Topics:** LangGraph · LLM workflow · AI agent · prompt engineering · structured output · Pydantic · Groq · Llama 3.3 · Google Gemini · YouTube Data API · Discord webhook · spaCy · SQLModel · SQLite · Prometheus · GitHub Actions · automation · Python

## What it does

1. Reads channel IDs from `channel_ids.txt` and asks the YouTube Data API for videos from the last 24 hours (two API units per channel).
2. Downloads each transcript with `youtube-transcript-api` (through a Webshare proxy outside development mode, because YouTube blocks cloud IPs).
3. Shrinks the transcript with a spaCy-based compressor that keeps entities, negations and key grammatical parts, so fewer tokens go to the LLM.
4. Runs a LangGraph state machine that can reject the video at any step:
   - **extract** ideas into a Pydantic model,
   - **bucket_filter** rejects off-topic content or content with no clear point,
   - **score** rates depth, non-obviousness and transferability; low totals are rejected,
   - **decide_post_type** then **write** the draft,
   - **final** approves only drafts with an average score of 0.75 or higher.
5. Sends approved drafts to Discord in chunks under the 2,000-character limit, and stores every result (approved or rejected, with the reason) in SQLite.

## Architecture

```mermaid
flowchart TD
  cron["GitHub Actions<br/>every 6 hours"] --> main["main.py"]
  ids[("channel_ids.txt")] --> main
  main --> yt["YouTube Data API<br/>latest uploads"]
  yt --> tr["youtube-transcript-api<br/>(Webshare proxy)"]
  tr --> comp["spaCy compressor<br/>fewer tokens"]
  comp --> g
  subgraph g["LangGraph workflow"]
    ex["extract"] --> bf{"bucket_filter"}
    bf -->|ok| sc{"score"}
    sc -->|ok| dp["decide_post_type"] --> wr["write"] --> fa{"final"}
    bf -->|reject| rj["reject"]
    sc -->|reject| rj
    fa -->|reject| rj
  end
  llm["LLMService<br/>Groq Llama 3.3 70B<br/>fallback: Gemini 2.0 Flash"] -.- g
  fa -->|approved| dc["Discord webhook"]
  g --> db[("SQLite via SQLModel<br/>insights + channel audit")]
  db -->|"committed back to repo"| cron
```

## Reliability features worth reusing

- **Provider fallback:** every LLM call tries Groq first and falls back to Gemini on failure.
- **Retries with backoff:** `tenacity` retries each provider up to 3 times with exponential wait (4 to 60 seconds).
- **Per-channel circuit breaker:** a channel that fails 3 runs in a row is skipped until reset with `--reset-circuits`.
- **Structured output:** prompts ask for JSON that must parse into Pydantic models; parse failures raise a typed error instead of passing bad data on.
- **Dry run:** `--dry-run` skips Discord and database writes (transcript and LLM calls still happen).
- **Rejection reasons are stored**, so you can see why a video was dropped and tune the prompts.
- **State without a server:** the SQLite file is committed back to the repo by the workflow, and a scheduled job prunes records older than 90 days.

## Tech stack

| Area | Tools |
|---|---|
| Orchestration | LangGraph `StateGraph` with conditional edges |
| LLMs | Groq API (`llama-3.3-70b-versatile`), Google Gen AI SDK (`gemini-2.0-flash`) |
| Validation and config | Pydantic, pydantic-settings |
| Text processing | spaCy (`en_core_web_sm`), tiktoken, polars |
| Data sources | YouTube Data API v3, youtube-transcript-api |
| Storage | SQLite, SQLModel |
| Observability | JSON logs (python-json-logger), Prometheus client counters and histograms |
| Delivery | Discord webhook |
| Scheduling | GitHub Actions cron |
| Testing | pytest |

## Run it locally

```bash
git clone https://github.com/Muhammad-Hamza-Khan-03/youtube_to_discord.git
cd youtube_to_discord
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env        # add YouTube, Groq, Gemini and Discord webhook values
python health_check.py      # checks keys and connections
python main.py --dry-run    # full run without posting
python main.py              # real run
pytest tests/
```

Set `DEVELOPMENT_MODE=true` to fetch transcripts without the proxy. Every value in `settings.py` (score threshold, lookback hours, models, temperature) can be overridden from `.env`.

## Run it on GitHub Actions

Add these repository secrets: `YOUTUBE_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `DISCORD_WEBHOOK_URL`, `WEBSHARE_USERNAME`, `WEBSHARE_PASSWORD`. The workflow in `.github/workflows/pipeline.yml` runs every six hours and can be started by hand with dry-run and reset-circuits switches.

## Limits

- Prometheus metrics are recorded in memory but no `/metrics` endpoint or push gateway is set up, so nothing scrapes them yet.
- The two score gates differ: the graph passes totals of 1.8 or more, but final approval needs an average of 0.75 (a total of 2.25), so the first gate rarely decides anything.
- Committing the database to the repo is simple but will grow history over time.
- In development; no claims about volume or latency.

## Project layout

```
main.py              services (YouTube, LLM, Discord, data) and the LangGraph workflow
prompts.py           extraction, scoring and draft prompts
settings.py          typed settings from .env
metrics.py           Prometheus counters and histograms
health_check.py      pre-flight checks
reset_circuits.py    clear channel circuit breakers
scripts/prune_db.py  delete old records
tests/               workflow and core tests
```

## What this project shows

- Building a multi-step LLM workflow with explicit reject paths instead of one large prompt.
- Getting reliable structured output from LLMs and handling provider failures.
- Running a stateful scheduled job on free CI infrastructure.
- Cutting token cost with NLP preprocessing.

## Author

Muhammad Hamza Khan, Full-Stack AI Engineer, Lahore, Pakistan · [Portfolio](https://muhammadhamzakhan.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/) · [GitHub](https://github.com/Muhammad-Hamza-Khan-03)
