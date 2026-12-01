"""Part D task 2 (6 marks): prompt design and few-shot ticket classification.

ChatPromptTemplate.from_messages | call-function | StrOutputParser, over the 146 readable tickets,
with mock_llm.reset() before each of three system prompts: weak, strong zero-shot, few-shot.
Reads:  data/raw/tickets.csv, data/raw/few_shot_examples.csv
Writes: outputs/ticket_classification.csv (ticket_id, true_category, zero_shot, few_shot)
Run:    python -m part_d.classify_tickets
"""
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import llm_client
import mock_llm
from config import OUTPUT_DIR, RAW_DIR

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLES = {"system": "system", "human": "user", "ai": "assistant"}  # langchain message .type -> API role

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = (
    "TICKET CLASSIFIER. You are a support-desk assistant for a TV and broadband provider. "
    "Your task is to classify the customer's support ticket into exactly one category. "
    f"The allowed labels are: {', '.join(LABELS)}. "
    "If the ticket mentions more than one topic, choose the one the customer actually wants done. "
    "Respond with only the label, in lower case, and nothing else. "
    "Do not create new labels."
)


def few_shot_prompt(examples):
    """Strong prompt plus the labelled examples in the exact 'Ticket: <text>' newline 'Label: <label>' format."""
    shots = "\n\n".join(f"Ticket: {row.text}\nLabel: {row.label}" for row in examples.itertuples())
    return f"{STRONG}\n\nExamples:\n\n{shots}"


def call_function(prompt_value):
    """Chain step: turn the formatted prompt into API messages, call the model, return its text."""
    messages = [{"role": ROLES[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return llm_client.call_llm(messages)


def build_chain():
    """prompt | call function | StrOutputParser. The system text is an input so braces in it are safe."""
    prompt = ChatPromptTemplate.from_messages([("system", "{system_prompt}"), ("human", "{ticket}")])
    return prompt | call_function | StrOutputParser()


def classify_all(chain, system_prompt, texts):
    """Run every ticket text through the chain after resetting the mock; returns (outputs, rate limits recovered)."""
    mock_llm.reset()
    llm_client.reset_stats()
    outputs = [chain.invoke({"system_prompt": system_prompt, "ticket": text}) for text in texts]
    return outputs, llm_client.STATS["rate_limited_recovered"]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)  # drop the 4 unreadable tickets
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv")
    print(f"readable tickets: {len(tickets)}; few-shot examples: {len(examples)}")

    chain = build_chain()
    prompts = {"weak": WEAK, "zero_shot": STRONG, "few_shot": few_shot_prompt(examples)}
    outputs = {}
    print("\nprompt | valid labels | correct | accuracy | rate limits recovered")
    for name, system_prompt in prompts.items():
        out, recovered = classify_all(chain, system_prompt, tickets["text"])
        outputs[name] = out
        valid = sum(o.strip() in LABELS for o in out)
        correct = sum(o.strip() == t for o, t in zip(out, tickets["true_category"]))
        print(f"{name} | {valid} of {len(out)} | {correct} | {correct / len(out):.2%} | {recovered}")

    result = tickets[["ticket_id", "true_category"]].assign(zero_shot=outputs["zero_shot"], few_shot=outputs["few_shot"])
    result.to_csv(OUTPUT_DIR / "ticket_classification.csv", index=False)

    wrong = tickets.assign(few_shot=outputs["few_shot"]).query("few_shot != true_category")
    print(f"\nfew-shot still wrong on {len(wrong)} tickets:")
    for row in wrong.itertuples():
        print(f"  {row.ticket_id} true={row.true_category} predicted={row.few_shot}: {row.text}")


if __name__ == "__main__":
    main()
