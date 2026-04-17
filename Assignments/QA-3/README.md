# AI ChatBot (Multi-Agent System)

A practice AI chatbot that demonstrates autonomous agent behavior, multi-model routing, and reinforcement learning concepts. Built with Python, FastAPI, and raw REST API calls (no SDK dependencies).

## Features

- **Multi-Agent Routing** -- Automatically routes queries to the best model:
  - Complex questions (explain, analyze, compare, etc.) go to **Gemini 2.5 Flash**
  - Simple questions go to **Groq (LLaMA 3.3 70B)** for faster responses
- **Automatic Fallback** -- If the primary model fails, the bot falls back to the other
- **Conversation Memory** -- Chat history is sent with each request so the AI remembers prior messages
- **Reward System (RL Simulation)** -- Thumbs up/down feedback adjusts a persistent reward score, simulating reinforcement learning from human feedback (RLHF)
- **Web UI** -- Chat bubble interface with dark/light mode toggle
- **Terminal Mode** -- Also runs as a CLI chatbot
- **API Key Sanitization** -- Keys are never leaked in error messages or logs

## Architecture

```
User Input
    |
    v
+-------------+
|   Router     |  Keywords detected? --> Gemini
|  (Decision)  |  Otherwise          --> Groq
+------+------+
       |
  +----+----+
  v         v
Groq      Gemini
Agent     Agent
  |         |
  v         v
Response -- If fails, fallback to the other agent
```

## Project Structure

```
ai-bot/
  main.py             # CLI chatbot + all agent/router logic
  app.py              # FastAPI web server (reuses main.py)
  templates/
    index.html        # Chat bubble UI (dark/light mode)
  .env                # API keys (not committed)
  reward.json         # Persistent reward score (auto-generated)
  pyproject.toml      # Dependencies and project config
```

## Setup

### Prerequisites

- **Python 3.13+** -- Check with `python3 --version`
  - macOS: `brew install python`
  - Windows: Download from [python.org](https://www.python.org/downloads/)
  - Linux: `sudo apt install python3`

- **uv (Python package manager)** -- Check with `uv --version`
  - macOS: `brew install uv`
  - Windows/Linux/macOS: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - See [uv installation docs](https://docs.astral.sh/uv/getting-started/installation/) for more options

- **API keys:**
  - [Gemini API key](https://aistudio.google.com/apikey) (Google AI Studio -- free tier available)
  - [Groq API key](https://console.groq.com/keys) (Groq Console -- free tier available)

### Installation

```bash
# Clone or navigate to the project
cd ai-bot

# Create virtual environment and install all dependencies
uv venv
uv sync
```

This installs: `requests`, `fastapi`, `uvicorn`, `jinja2`, `python-dotenv`

### Configure API Keys

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your-gemini-key-here
GROQ_API_KEY=your-groq-key-here
```

## Usage

### Web App (Recommended)

```bash
uv run uvicorn app:app --reload
```

Open http://localhost:8000 in your browser.

### Using the Management Script

```bash
uv run manage.py start      # Start server in background
uv run manage.py stop       # Stop the server
uv run manage.py status     # Check if server is running
uv run manage.py restart    # Restart the server
```

Server logs are written to `.server.log` -- view them with `tail -f .server.log`

### Terminal Mode

```bash
uv run main.py
```

Type messages and press Enter. Type `exit` to quit.

## How It Works

### Agent Routing

The router checks for keywords like "explain", "analyze", "why", "compare" in the user's message. If found, it routes to Gemini (better at reasoning). Otherwise, it routes to Groq (faster responses).

### Conversation Memory

Both APIs support multi-turn conversations. The bot maintains a `chat_history` list and sends the full history with each request, allowing the AI to reference earlier messages.

### Reward System

The web UI shows thumbs up/down buttons on each bot response. Clicking them sends feedback to the server, which adjusts the reward score. The score is saved to `reward.json` so it persists across server restarts. This simulates how real RL agents learn from human feedback.

## Key Concepts Demonstrated

| Concept | Implementation |
|---------|---------------|
| Autonomous Agent | Continuous loop that perceives, decides, and acts |
| Multi-Agent System | Two AI models with intelligent routing |
| Reinforcement Learning | Reward score from human feedback (RLHF) |
| Graceful Degradation | Automatic fallback when an API fails |
| API Integration | Raw HTTP requests to Gemini and Groq REST APIs |
| Secure API Handling | Environment variables + error sanitization |
| Data Persistence | JSON file storage for reward score |
| Web Deployment | FastAPI server with HTML/JS frontend |
