# YouTube to Discord Pipeline

A LangGraph automation project that extracts insights from YouTube transcripts and prepares draft content for Discord delivery. The project is in development; its repository documents setup, dry-run checks, persistence, and monitoring integrations.

[Portfolio case study](https://muhammadhamzakhan.vercel.app/projects/youtube-discord/) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/)

## Workflow and scope

A Python and LangGraph workflow that extracts insights from YouTube transcripts and prepares drafts for Discord. Pydantic validates the structured drafts, SQLModel stores project data in SQLite, and Prometheus metrics and structured JSON logs make node activity easier to inspect. The project config supports Groq and Gemini model paths.

Use `python main.py --dry-run` to avoid posting to Discord. It can still depend on transcript fetches and configured model or storage services. For a no-network test, stub the providers. No delivery-volume or latency benchmark is claimed.

## Orchestration and diagnostics

This LangGraph transcript-to-Discord automation handles information extraction before delivery. Agent orchestration separates transcript processing, insight scoring and draft approval from the Discord notification step. A dry run skips Discord delivery. Structured logging and Prometheus instrumentation help trace the run; configured transcript and model calls may still occur.

## 🛠 Tech Stack
- **Engine**: Python 3.12+, LangGraph
- **LLMs**: Groq (Primary: Llama-3.3-70B), Gemini (Fallback: 2.0-Flash)
- **Storage**: SQLite (SQLModel)
- **Metrics**: Prometheus

## 🚀 Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

2. **Configure**:
   - Copy `.env.example` to `.env` and add your API keys.
   - List YouTube channel IDs in `channel_ids.txt`.

3. **Pre-flight Check**:
   ```bash
   python health_check.py
   ```

4. **Run**:
   ```bash
   python main.py
   # Check without posting to Discord
   python main.py --dry-run
   ```

## 🧪 Development
- **health-check**: `python health_check.py`
- **Tests**: `pytest tests/`
- **Logs**: Structured JSON logs in `script.log`.
- **Database**: `data/insights.db`.
