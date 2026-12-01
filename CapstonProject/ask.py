"""ask.py -- ask the Copilot questions from the command line (offline mock model, no key).

Interactive:   python ask.py
One question:  python ask.py "How long does a refund take if my recharge failed?"

At the prompt:
  <question>            policy question, answered from the policy documents (or "I don't have enough information")
  /ticket <text>        classify a support ticket (few-shot) and extract its fields
  /brief <TP#####>      retention brief for one of the 15 priority subscribers
  /help, /quit

If the embedding model cannot be downloaded but is already cached, run with HF_HUB_OFFLINE=1.
"""
import json
import sys

import pandas as pd

import copilot
import mock_llm
from config import RAW_DIR
from part_d import classify_tickets, extract_tickets, rag

HELP = __doc__.split("At the prompt:")[1].strip()


def ask_policy(question):
    """Answer a policy question and show where the answer came from."""
    answer, hits = rag.answer(question)
    print(answer)
    if hits[0]["similarity"] < rag.SIMILARITY_THRESHOLD:
        note = f"best match below the {rag.SIMILARITY_THRESHOLD} threshold, so the model was not called"
    elif answer == rag.FALLBACK:
        note = "the model found no supporting sentence in the retrieved text"
    else:
        note = "answered from the retrieved text"
    print(f"  [{note}; top matches: " + ", ".join(f"{h['source']} {h['similarity']:.3f}" for h in hits) + "]")


def ask_ticket(text, chain, system_prompt):
    """Classify one ticket (few-shot prompt) and extract its fields (validated, with retry)."""
    label = chain.invoke({"system_prompt": system_prompt, "ticket": text})
    status, attempts, record, _ = extract_tickets.extract_ticket(text)
    print(f"category: {label}")
    print(f"extraction: {status} (attempts: {attempts})")
    print(json.dumps(json.loads(record.model_dump_json()), indent=2) if record else "  (needs manual review)")


def ask_brief(subscriber_id):
    """Show the retention brief for a priority subscriber."""
    try:
        result = copilot.build_brief(subscriber_id.upper())
    except KeyError:
        ids = pd.read_csv(copilot.PRIORITY_PATH)["subscriber_id"].tolist()
        print(f"{subscriber_id} is not in the priority list. Try one of: {', '.join(ids)}")
        return
    print("facts:", json.dumps(result["facts"]))
    print("brief:", result["brief"].model_dump_json(indent=2) if result["brief"] else "needs manual review")


def handle(line, chain, system_prompt):
    """Run one input line; returns False to quit."""
    line = line.strip()
    if not line:
        return True
    if line in ("/quit", "/exit", "quit", "exit"):
        return False
    if line == "/help":
        print(HELP)
    elif line.startswith("/ticket "):
        ask_ticket(line[len("/ticket "):], chain, system_prompt)
    elif line.startswith("/brief "):
        ask_brief(line[len("/brief "):].strip())
    elif line.startswith("/"):
        print("Unknown command. Type /help.")
    else:
        ask_policy(line)
    return True


def main(argv):
    print("loading (the embedding model takes a few seconds)...", file=sys.stderr)
    mock_llm.reset()
    rag.build_collection()
    chain = classify_tickets.build_chain()
    system_prompt = classify_tickets.few_shot_prompt(pd.read_csv(RAW_DIR / "few_shot_examples.csv"))
    if argv:
        handle(" ".join(argv), chain, system_prompt)
        return
    print("Ask a policy question, or /help. Type /quit to leave.")
    while True:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not handle(line, chain, system_prompt):
            break


if __name__ == "__main__":
    main(sys.argv[1:])
