"""Run the hand-written test set against the running API and print a results table.

    python eval/run_eval.py --upload                  # upload eval PDFs, then run both arms
    python eval/run_eval.py --arms retry --judge      # one arm, with an LLM faithfulness judge
    python eval/run_eval.py --no-hybrid --no-rerank --no-parent --arms retry   # retrieval baseline
    python eval/run_eval.py --summarize               # table from saved results (after hand grading)

questions.csv columns: id, type, file, question, expected_page, expected_answer, history_question
  type: text | followup | scanned | chart | none
  file: PDF filename in eval/ (blank for "none" questions, which search everything)

Measures:
  Hit@5         expected page is among the top 5 retrieved chunks
  MRR           mean of 1/rank of the expected page (0 when it isn't retrieved)
  Correct       graded by hand in results_<arm>.csv ("correct" column, 1 or 0)
  Faithfulness  share of answers whose every claim is supported by the passages (LLM judge)
  Refusals      "I don't know" on questions the PDFs can't answer
  Latency       p50 and p95 seconds per question
  Cost          average USD per question, from token usage
"""
import argparse
import csv
import os
import statistics
import sys
from pathlib import Path

import requests

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
API = os.getenv("API_URL", "http://127.0.0.1:8000")
KEY = os.getenv("INTERNAL_API_KEY", "dev-internal-key")
USER = "eval-runner"
HEADERS = {"x-internal-key": KEY, "x-user-id": USER}


def post(path, **kw):
    r = requests.post(f"{API}{path}", headers=HEADERS, timeout=600, **kw)
    r.raise_for_status()
    return r.json()


def chat(question, history, doc_ids, options):
    return post("/v1/chat", json={"question": question, "history": history, "doc_ids": doc_ids,
                                  "options": options, "debug": True})


def judge_faithful(question: str, answer: str, passages: list[dict]) -> int:
    """1 if every claim in the answer is supported by the passages, else 0."""
    from app.llm import get_llm, text_of

    ctx = "\n\n".join(f"[{i}] (p.{p['page']}) {p['text'][:3000]}" for i, p in enumerate(passages, 1))
    verdict = text_of(get_llm().invoke([
        {"role": "system", "content": "You check answers for hallucination. Reply with exactly SUPPORTED "
         "if every factual claim in the answer is stated in the passages, otherwise UNSUPPORTED."},
        {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer: {answer}"},
    ]))
    return int(verdict.upper().startswith("SUPPORTED"))


def pct(values, p):
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(sorted(values), n=100, method="inclusive")[p - 1]


def run_arm(arm, rows, name_to_id, base_options, judge):
    options = {**base_options, "use_retry": arm == "retry"}
    out_rows = []
    for row in rows:
        doc_id = name_to_id.get(row["file"].strip()) if row.get("file", "").strip() else None
        doc_ids = [doc_id] if doc_id else None
        history = []
        if row.get("history_question", "").strip():
            first = chat(row["history_question"], [], doc_ids, options)
            history = [{"role": "user", "content": row["history_question"]},
                       {"role": "assistant", "content": first["answer"]}]
        res = chat(row["question"], history, doc_ids, options)
        pages = [h["page"] for h in res["retrieved"] if not doc_id or h["doc_id"] == doc_id]
        exp = row.get("expected_page", "").strip()
        rank = pages.index(int(exp)) + 1 if exp and int(exp) in pages else 0
        faithful = ""
        if judge and not res["refused"]:
            faithful = judge_faithful(row["question"], res["answer"], res.get("passages", []))
        out_rows.append({
            **row, "arm": arm,
            "retrieved_pages": " ".join(map(str, pages)),
            "hit_top5": "" if not exp else int(rank > 0),
            "reciprocal_rank": "" if not exp else (round(1 / rank, 3) if rank else 0),
            "refused": int(res["refused"]),
            "correct_refusal": "" if row["type"] != "none" else int(res["refused"]),
            "faithful": faithful,
            "rewrites": res["rewrites"],
            "seconds": res["seconds"],
            "cost_usd": res["usage"]["cost_usd"],
            "answer": res["answer"],
            "cited_pages": " ".join(str(c["page"]) for c in res["citations"]),
            "correct": "",  # grade by hand: 1 or 0
        })
        print(f"[{arm}] {row['id']}: rank={rank or '-'} refused={res['refused']} {res['seconds']}s ${res['usage']['cost_usd']}")
    path = HERE / f"results_{arm}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {path}")


def summarize(arms):
    measures = ["Hit@5", "MRR", "Correct answers", "Faithfulness", "Correct refusals",
                "Latency p50 / p95", "Cost per question"]
    stats = {}
    for arm in arms:
        path = HERE / f"results_{arm}.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        ans = [r for r in rows if r["type"] != "none"]
        hits = [int(r["hit_top5"]) for r in ans if r["hit_top5"] != ""]
        rr = [float(r["reciprocal_rank"]) for r in ans if r["reciprocal_rank"] != ""]
        graded = [int(r["correct"]) for r in ans if r["correct"].strip()]
        faith = [int(r["faithful"]) for r in rows if r.get("faithful", "").strip()]
        refusals = [int(r["correct_refusal"]) for r in rows if r["type"] == "none"]
        secs = [float(r["seconds"]) for r in rows]
        costs = [float(r["cost_usd"]) for r in rows]
        stats[arm] = {
            "Hit@5": f"{sum(hits)}/{len(hits)} ({100 * sum(hits) / max(len(hits), 1):.0f}%)",
            "MRR": f"{statistics.mean(rr):.2f}" if rr else "-",
            "Correct answers": f"{sum(graded)}/{len(graded)}" if graded else "grade by hand",
            "Faithfulness": f"{100 * sum(faith) / len(faith):.0f}%" if faith else "run with --judge",
            "Correct refusals": f"{sum(refusals)}/{len(refusals)}",
            "Latency p50 / p95": f"{pct(secs, 50):.1f} s / {pct(secs, 95):.1f} s",
            "Cost per question": f"${statistics.mean(costs):.4f}" if costs else "-",
        }
    arms = [a for a in arms if a in stats]
    print("\n| Measure | " + " | ".join(arms) + " |")
    print("|---|" + "---|" * len(arms))
    for m in measures:
        print(f"| {m} | " + " | ".join(stats[a][m] for a in arms) + " |")


def upload_eval_pdfs(names):
    for name in names:
        path = HERE / name
        with open(path, "rb") as f:
            res = post("/v1/documents", files={"file": (name, f, "application/pdf")})
        print(f"uploaded {name}: {res['state']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["no_retry", "retry"], choices=["no_retry", "retry"])
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--upload", action="store_true", help="upload the PDFs named in questions.csv first")
    p.add_argument("--judge", action="store_true", help="score faithfulness with the chat model")
    p.add_argument("--no-hybrid", action="store_true")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--no-parent", action="store_true")
    a = p.parse_args()
    if a.summarize:
        return summarize(a.arms)

    rows = [r for r in csv.DictReader(open(HERE / "questions.csv", encoding="utf-8")) if r.get("question", "").strip()]
    files = sorted({r["file"].strip() for r in rows if r["file"].strip()})
    if a.upload:
        import time
        upload_eval_pdfs(files)
        while any(d["state"] == "processing" for d in
                  requests.get(f"{API}/v1/documents", headers=HEADERS, timeout=30).json()):
            time.sleep(2)
    docs = requests.get(f"{API}/v1/documents", headers=HEADERS, timeout=30).json()
    name_to_id = {d["filename"]: d["doc_id"] for d in docs if d["state"] == "ready"}
    if missing := [f for f in files if f not in name_to_id]:
        sys.exit(f"Not uploaded yet: {', '.join(missing)}. Run with --upload.")

    base = {}
    if a.no_hybrid:
        base["hybrid"] = False
    if a.no_rerank:
        base["rerank"] = False
    if a.no_parent:
        base["parent_pages"] = False
    for arm in a.arms:
        run_arm(arm, rows, name_to_id, base, a.judge)
    summarize(a.arms)


if __name__ == "__main__":
    main()
