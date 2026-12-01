"""Part D task 4 (c, d, e): evaluate retrieval, calibrate the threshold, compare chunk sizes.

(c) top-3 file hits / top-1 hits / similarity ranges / keyword baseline on data/raw/policy_eval.csv
(d) rejection threshold; grounded vs ungrounded answers for all 16 questions
    Writes: outputs/rag_eval.csv (question, expected_file, top1_source, top1_similarity,
            hit_at_3, grounded_answer, ungrounded_answer)
(e) rebuild with size=200, overlap=30 and compare
Run:    python -m part_d.eval_rag
Offline run (model already cached): HF_HUB_OFFLINE=1 python -m part_d.eval_rag
"""
import re

import pandas as pd

import llm_client
import mock_llm
from config import OUTPUT_DIR, POLICY_DIR, RAW_DIR
from part_d import rag


def norm(text):
    """Lower-case and collapse whitespace so a fact still matches when a chunk boundary left stray line breaks."""
    return " ".join(str(text).lower().split())


def words(text):
    """Lower-case words minus the mock's stop words."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_baseline(question):
    """Policy file sharing the most words with the question (ties go to the alphabetically first file)."""
    q = words(question)
    best, best_n = None, -1
    for path in sorted(POLICY_DIR.glob("*.txt")):
        n = len(q & words(path.read_text()))
        if n > best_n:
            best, best_n = path.name, n
    return best


def run_answers(questions, threshold, size, overlap):
    """Grounded answers for every question (mock reset first); returns [(answer, hits)]."""
    mock_llm.reset()
    return [rag.answer(q, threshold, 3, size, overlap) for q in questions]


def chunk_size_report(eval_df, threshold, size, overlap):
    """Chunk count, facts present in the top-3 chunks, and grounded answers containing the fact (answerable questions)."""
    ans = eval_df[eval_df["expected_file"].notna()]
    in_top3 = sum(norm(f) in norm(" ".join(h["text"] for h in rag.retrieve(q, 3, size, overlap)))
                  for q, f in zip(ans["question"], ans["expected_fact"]))
    answers = run_answers(ans["question"], threshold, size, overlap)
    in_answer = sum(norm(f) in norm(a) for (a, _), f in zip(answers, ans["expected_fact"]))
    return len(rag.policy_chunks(size, overlap)), in_top3, in_answer, len(ans)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"embedding function: {rag.embedding_name()}")
    eval_df = pd.read_csv(RAW_DIR / "policy_eval.csv", keep_default_na=False).replace("", pd.NA)
    answerable = eval_df["expected_file"].notna()

    # (b) chunk counts per file
    counts = pd.Series([src for src, _, _ in rag.policy_chunks()]).value_counts().sort_index()
    print(f"\n== (a) chunks at size=400, overlap=60: {counts.sum()} total\n{counts.to_string()}")

    # (c) retrieval evaluation
    top = [rag.retrieve(q, 3) for q in eval_df["question"]]
    eval_df["top1_source"] = [h[0]["source"] for h in top]
    eval_df["top1_similarity"] = [h[0]["similarity"] for h in top]
    eval_df["hit_at_3"] = [pd.NA if pd.isna(e) else e in {x["source"] for x in h}
                           for e, h in zip(eval_df["expected_file"], top)]
    ans, unans = eval_df[answerable], eval_df[~answerable]
    kw_correct = sum(keyword_baseline(q) == e for q, e in zip(ans["question"], ans["expected_file"]))
    print("\n== (c) retrieval on policy_eval.csv")
    print(f"answerable: top-3 file hits {int(ans['hit_at_3'].sum())} of {len(ans)}; "
          f"top-1 file correct {int((ans['top1_source'] == ans['expected_file']).sum())} of {len(ans)}")
    print(f"top-1 similarity, answerable: {ans['top1_similarity'].min():.3f} to {ans['top1_similarity'].max():.3f} "
          f"(mean {ans['top1_similarity'].mean():.3f})")
    print("top-1 similarity, unanswerable:", [(q, round(s, 3)) for q, s in zip(unans["question"], unans["top1_similarity"])])
    print(f"keyword baseline top-1 correct: {kw_correct} of {len(ans)}")

    # (d) threshold, grounded vs ungrounded
    lowest_ans, highest_unans = ans["top1_similarity"].min(), unans["top1_similarity"].max()
    midpoint = (lowest_ans + highest_unans) / 2
    threshold = round(midpoint, 2)
    print(f"\n== (d) lowest answerable {lowest_ans:.3f}, highest unanswerable {highest_unans:.3f}, "
          f"midpoint {midpoint:.3f} -> threshold {threshold}; margin between the ranges {lowest_ans - highest_unans:.3f}")
    print(f"threshold used by rag.answer by default: {rag.SIMILARITY_THRESHOLD}")
    assert threshold == rag.SIMILARITY_THRESHOLD, "update rag.SIMILARITY_THRESHOLD to the calibrated value"

    grounded = run_answers(eval_df["question"], threshold, 400, 60)
    eval_df["grounded_answer"] = [a for a, _ in grounded]
    mock_llm.reset()
    eval_df["ungrounded_answer"] = [
        llm_client.call_llm([{"role": "system", "content": rag.UNGROUNDED_SYSTEM}, {"role": "user", "content": q}])
        for q in eval_df["question"]]

    contains = sum(norm(f) in norm(a) for a, f in zip(eval_df.loc[answerable, "grounded_answer"], ans["expected_fact"]))
    fallback = int((unans.index.map(lambda i: eval_df.loc[i, "grounded_answer"]) == rag.FALLBACK).sum())
    print(f"grounded answers containing the expected fact: {contains} of {len(ans)}; "
          f"fallback sentence on unanswerable: {fallback} of {len(unans)}")
    print(f"ungrounded: {eval_df['ungrounded_answer'].nunique()} distinct answer(s) across {len(eval_df)} questions: "
          f"{eval_df['ungrounded_answer'].iloc[0]!r}")

    eval_df[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3",
             "grounded_answer", "ungrounded_answer"]].to_csv(OUTPUT_DIR / "rag_eval.csv", index=False)

    # (e) chunk size
    print("\n== (e) chunk size comparison (same threshold)")
    print("size/overlap | chunks | expected fact in top-3 chunks | grounded answers containing it")
    for size, overlap in ((400, 60), (200, 30)):
        n, top3, in_ans, total = chunk_size_report(eval_df, threshold, size, overlap)
        print(f"{size}/{overlap} | {n} | {top3} of {total} | {in_ans} of {total}")
    small = [h[0]["similarity"] for h in (rag.retrieve(q, 3, 200, 30) for q in ans["question"])]
    print(f"200/30 top-1 similarity on answerable questions: min {min(small):.3f}; "
          f"below threshold {sum(s < threshold for s in small)} of {len(small)}")


if __name__ == "__main__":
    main()
