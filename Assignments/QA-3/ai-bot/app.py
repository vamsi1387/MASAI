from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import json
from pathlib import Path

# Reuse all agent logic from main.py
from main import get_ai_response, route_model, sanitize_error

app = FastAPI(title="AI ChatBot")
templates = Jinja2Templates(directory="templates")

# ---------- Persistent storage ----------
# reward.json acts as our simple "database" — survives server restarts
REWARD_FILE = Path(__file__).parent / "reward.json"


def load_reward():
    """Read reward score from disk. Returns 0 if file doesn't exist yet."""
    if REWARD_FILE.exists():
        data = json.loads(REWARD_FILE.read_text())
        return data.get("reward", 0)
    return 0


def save_reward(value):
    """Write reward score to disk."""
    REWARD_FILE.write_text(json.dumps({"reward": value}))


# In-memory state
chat_history = []
reward = load_reward()  # Load persisted reward on startup


# ---------- Request/Response models ----------
# Pydantic models define the shape of JSON data the API accepts and returns.
# FastAPI uses these to automatically validate incoming data and generate docs.

class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str
    model_used: str | None
    reward: int
    routed_to: str


class FeedbackRequest(BaseModel):
    vote: str  # "up" or "down"


# ---------- Routes ----------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the chat UI page."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Handle a chat message: route to AI, update history and reward."""
    global reward

    user_message = req.message.strip()
    if not user_message:
        return ChatResponse(reply="Please say something!", model_used=None, reward=reward, routed_to="none")

    routed_to = route_model(user_message)
    response, model_used = get_ai_response(user_message, chat_history)

    # Save to conversation memory
    if model_used:
        chat_history.append({"role": "user", "content": user_message})
        chat_history.append({"role": "assistant", "content": response})

    return ChatResponse(
        reply=response,
        model_used=model_used,
        reward=reward,
        routed_to=routed_to,
    )


@app.get("/reward")
async def get_reward():
    """Return the current reward score (used by frontend on page load)."""
    return {"reward": reward}


@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    """Handle thumbs up/down feedback — adjusts the reward score."""
    global reward
    if req.vote == "up":
        reward += 1
    elif req.vote == "down":
        reward -= 1
    save_reward(reward)
    return {"reward": reward}


@app.post("/reset")
async def reset():
    """Reset chat history and reward score."""
    global reward
    chat_history.clear()
    reward = 0
    save_reward(reward)
    return {"status": "reset"}
