"""Part D task 1 (demonstrations): show llm_client.call_llm behaves as specified.

Calling mock_llm.reset() before each:
  (a) no Authorization header -> 401, wrong URL -> 404
  (b) max_tokens=3 -> finish_reason "length"
  (c) no memory: "What is my name?" alone vs. with the earlier turn "My name is Asha."
  (d) 30 simple calls -> exactly 3 rate-limited (429) responses recovered, 33 calls to post in total
Run:    python -m part_d.demo_client
"""
import llm_client
import mock_llm

USER = lambda text: {"role": "user", "content": text}  # noqa: E731


def status_of(**kwargs):
    """HTTP status the client raised on for a deliberately wrong request."""
    try:
        llm_client.call_llm([USER("hello")], **kwargs)
    except llm_client.LLMError as err:
        return err.status_code
    return 200


def main():
    mock_llm.reset()
    no_auth = status_of(headers={"Content-Type": "application/json"})
    mock_llm.reset()
    wrong_url = status_of(url="https://example.invalid/v1/chat")
    print(f"(a) no Authorization header: {no_auth}; wrong URL: {wrong_url}")

    mock_llm.reset()
    llm_client.call_llm([USER("Tell me about your plans for the weekend please.")], max_tokens=3)
    print(f"(b) max_tokens=3: finish_reason = {llm_client.LAST_CALL['finish_reason']!r}")

    mock_llm.reset()
    alone = llm_client.call_llm([USER("What is my name?")])
    mock_llm.reset()
    with_memory = llm_client.call_llm([USER("My name is Asha."),
                                      {"role": "assistant", "content": "Nice to meet you, Asha."},
                                      USER("What is my name?")])
    print(f"(c) alone: {alone!r}; with the earlier turn in messages: {with_memory!r}")

    mock_llm.reset()
    llm_client.reset_stats()
    for i in range(30):
        llm_client.call_llm([USER(f"Hello {i}")])
    print(f"(d) 30 calls: rate-limited responses recovered = {llm_client.STATS['rate_limited_recovered']}, "
          f"calls to post = {mock_llm._state['calls']}")


if __name__ == "__main__":
    main()
