"""Part D task 3 (8 marks): validated structured extraction with retry and graceful failure.

Chain: prompt (TICKET EXTRACTOR + format instructions; human message is exactly the ticket text)
       | call function | PydanticOutputParser(TicketRecord).
Retry up to 2 times on OutputParserException (append bad reply + "VALIDATION ERROR: ..."),
then record status "manual_review" and carry on; never crash.
Reads:  data/raw/tickets.csv (all 150, file order, mock_llm.reset() first)
Writes: outputs/ticket_extractions.jsonl (ticket_id, status, attempts, record)
Run:    python -m part_d.extract_tickets      (also demonstrates the three Pydantic behaviours)
"""
import json
import re
from collections import Counter

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

import llm_client
import mock_llm
from config import OUTPUT_DIR, RAW_DIR
from part_d.classify_tickets import call_function
from part_d.schemas import TicketRecord

MAX_RETRIES = 2
SYSTEM = (
    "TICKET EXTRACTOR. Read the customer's support ticket and extract the fields below. "
    "Reply with one JSON object only, no other text.\n{format_instructions}"
)

parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]).partial(
    format_instructions=parser.get_format_instructions())
generate = prompt | call_function  # ticket text in, raw model reply out; the parser is applied next


def demo_pydantic():
    """Show what Pydantic does with three hand-made inputs."""
    ok = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
    print(f'urgency "3" -> {ok.urgency!r} ({type(ok.urgency).__name__}): the string is converted to an int')
    for label, bad in (("urgency=9", {"category": "billing", "urgency": 9, "wants_refund": False}),
                       ('category="refund"', {"category": "refund", "urgency": 3, "wants_refund": False})):
        try:
            TicketRecord(**bad)
        except ValidationError as err:
            e = err.errors()[0]
            print(f"{label} -> ValidationError: field {e['loc'][0]!r}, error type {e['type']!r}")


def first_failure_kind(err):
    """Classify a parse failure for the report: not JSON at all, or JSON that breaks the schema."""
    text = str(err)
    if "Invalid json output" in text:
        return "not valid JSON"
    field = re.search(r"validation error for TicketRecord\s+(\w+)", text)
    return f"schema: {field.group(1)} invalid" if field else "schema: other"


def extract_ticket(text):
    """Extract one ticket with up to MAX_RETRIES corrections; never raises.

    Returns (status, attempts, record_or_None, first_failure_or_None). status is "valid" (first
    attempt), "valid_after_retry", or "manual_review" when every attempt failed.
    """
    messages = [{"role": {"system": "system", "human": "user"}[m.type], "content": m.content}
                for m in prompt.invoke({"ticket": text}).to_messages()]
    first_failure = None
    for attempt in range(1, MAX_RETRIES + 2):
        reply = generate.invoke({"ticket": text}) if attempt == 1 else llm_client.call_llm(messages)
        try:
            record = parser.parse(reply)
        except OutputParserException as err:
            first_failure = first_failure or first_failure_kind(err)
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"VALIDATION ERROR: {err}"}]
            continue
        return ("valid" if attempt == 1 else "valid_after_retry"), attempt, record, first_failure
    return "manual_review", MAX_RETRIES + 1, None, first_failure


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    demo_pydantic()

    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    mock_llm.reset()
    llm_client.reset_stats()
    status_count, failures, records = Counter(), Counter(), []
    with open(OUTPUT_DIR / "ticket_extractions.jsonl", "w") as f:
        for row in tickets.itertuples():
            status, attempts, record, failure = extract_ticket(row.text)
            status_count[status] += 1
            if failure:
                failures[failure] += 1
            if record:
                records.append(record)
            f.write(json.dumps({"ticket_id": row.ticket_id, "status": status, "attempts": attempts,
                                "record": json.loads(record.model_dump_json()) if record else None}) + "\n")

    print(f"\ntickets processed: {len(tickets)}")
    print(f"outcomes: {dict(status_count)}")
    print(f"first-attempt failures: {sum(failures.values())} -> {dict(failures)}")
    print(f"rate-limited responses recovered: {llm_client.STATS['rate_limited_recovered']}")
    print(f"among {len(records)} valid records: wants_refund true = {sum(r.wants_refund for r in records)}, "
          f"null subscriber_id = {sum(r.subscriber_id is None for r in records)}")


if __name__ == "__main__":
    main()
