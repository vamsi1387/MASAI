import requests
import os
import re
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def sanitize_error(error):
    """Remove API keys from error messages to avoid leaking secrets."""
    return re.sub(r'key=[^&\s]+', 'key=***', str(error))


# -----------------------------
# GEMINI AGENT
# -----------------------------
def get_gemini_response(user_message, chat_history=None):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise Exception("GEMINI_API_KEY not set.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"

    # Convert chat history to Gemini's format
    # Gemini uses "user"/"model" roles, not "user"/"assistant"
    contents = []
    if chat_history:
        for msg in chat_history:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_message}]})

    payload = {"contents": contents}
    headers = {"Content-Type": "application/json"}

    response = requests.post(url, json=payload, headers=headers)
    response.raise_for_status()
    data = response.json()

    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        raise Exception(f"Unexpected Gemini response: {data}")


# -----------------------------
# GROQ AGENT
# -----------------------------
def get_groq_response(user_message, chat_history=None):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise Exception("GROQ_API_KEY not set.")

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Build messages array with history
    # Groq uses OpenAI format: "user"/"assistant" — matches our history format
    messages = []
    if chat_history:
        messages.extend(chat_history)
    messages.append({"role": "user", "content": user_message})

    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": messages,
    }

    response = requests.post(url, json=payload, headers=headers)
    response.raise_for_status()
    data = response.json()

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise Exception(f"Unexpected Groq response: {data}")


# -----------------------------
# ROUTER (Decision Agent)
# -----------------------------
# Keywords that suggest complex reasoning → route to Gemini (stronger model)
COMPLEX_KEYWORDS = ["explain", "analyze", "compare", "why", "how does", "summarize", "write"]


def route_model(user_message):
    message_lower = user_message.lower()
    for keyword in COMPLEX_KEYWORDS:
        if keyword in message_lower:
            return "gemini"
    return "groq"


# -----------------------------
# MAIN AI RESPONSE (with fallback)
# -----------------------------
def get_ai_response(user_message, chat_history=None):
    model_choice = route_model(user_message)
    print(f"  [Routing → {model_choice.upper()}]")

    agents = {
        "groq": get_groq_response,
        "gemini": get_gemini_response,
    }
    fallback = "gemini" if model_choice == "groq" else "groq"

    try:
        return agents[model_choice](user_message, chat_history), model_choice
    except Exception as e:
        print(f"  [Fallback → {fallback.upper()}] {sanitize_error(e)}")
        try:
            return agents[fallback](user_message, chat_history), fallback
        except Exception as e2:
            return f"Both APIs failed: {sanitize_error(e2)}", None


# -----------------------------
# MAIN LOOP
# -----------------------------
def main():
    print("=" * 50)
    print("  AI ChatBot (Multi-Agent System)")
    print("  Type 'exit' to quit")
    print("=" * 50)

    reward = 0
    chat_history = []  # Stores the full conversation for memory

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            print(f"\nFinal Reward Score: {reward}")
            print("Goodbye! Bot shutting down.")
            break

        if not user_input:
            print("Bot: Please say something!")
            continue

        response, model_used = get_ai_response(user_input, chat_history)
        print(f"Bot: {response}")

        # Save to chat history for memory
        if model_used:
            chat_history.append({"role": "user", "content": user_input})
            chat_history.append({"role": "assistant", "content": response})

        # Reward system
        if "good" in user_input.lower():
            reward += 1
            print(f"  [Reward +1 | Total: {reward}]")
        elif "bad" in user_input.lower():
            reward -= 1
            print(f"  [Reward -1 | Total: {reward}]")


if __name__ == "__main__":
    main()