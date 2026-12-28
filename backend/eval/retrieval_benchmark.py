"""Retrieval benchmark: how much each retrieval stage helps, on pages built to be confused.

Makes a 40-page handbook (5 offices x 8 topics, every page shaped alike, each with its own facts),
uploads it to a running API, and asks 90 questions: 40 that reuse the page's words, 40
paraphrases ("the German office" for Berlin, "grab lunch" for canteen) and 10 that name a code
only one page contains ("which office uses extension 4821?"). For each pipeline
configuration it reports Hit@1, Hit@5, MRR and latency, from the pages the API retrieved.

Retrieval only: answers come from whatever CHAT_MODEL the API runs (CHAT_MODEL=fake is enough).

    python eval/retrieval_benchmark.py --key <INTERNAL_API_KEY> [--api http://127.0.0.1:8000]
"""
import argparse
import io
import json
import random
import statistics
import time

import httpx
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OFFICES = {  # name -> how a paraphrase refers to it
    "Lisbon": "the Portugal office", "Berlin": "the German office", "Toronto": "the Canadian office",
    "Pune": "the India office", "Austin": "the Texas office",
}


def topics(rng: random.Random) -> list[dict]:
    """One fact per topic, with a literal and a paraphrased question. {o} is the office."""
    h1, h2 = rng.randint(7, 9), rng.randint(17, 21)
    lunch1, lunch2 = rng.choice(["11:30", "12:00", "12:30"]), rng.choice(["14:00", "14:30", "15:00"])
    spots, fee = rng.randint(20, 300), rng.randint(3, 15)
    floor, desk = rng.randint(2, 9), rng.randint(100, 999)
    ext, hours = rng.randint(1000, 9999), rng.choice(["8 am to 6 pm", "9 am to 5 pm", "7 am to 7 pm"])
    nights, rate = rng.randint(2, 6), rng.randint(90, 260)
    years, model = rng.randint(2, 5), rng.choice(["ThinkPad T14", "MacBook Pro 14", "Dell Latitude 7450"])
    days, extra = rng.randint(8, 16), rng.choice(["Carnival Tuesday", "the company founding day", "a regional harvest festival"])
    return [
        {"title": "Office hours",
         "fact": f"The {{o}} building opens at {h1} am and closes at {h2 - 12} pm on weekdays. Weekend access needs a manager's approval.",
         "literal": "What time does the {o} building open on weekdays?",
         "para": "How early can I get into {p} in the morning?",
         "answer": f"{h1} am"},
        {"title": "Canteen",
         "fact": f"The {{o}} canteen serves lunch from {lunch1} to {lunch2}. Vegetarian and vegan options are available every day.",
         "literal": "When does the {o} canteen serve lunch?",
         "para": "Until what time can I grab a meal at {p}?",
         "answer": lunch2},
        {"title": "Parking",
         "fact": f"The {{o}} car park has {spots} spaces. Staff pay {fee} euros per month, deducted from salary.",
         "literal": "How many spaces does the {o} car park have?",
         "para": "How much does it cost to leave my car at {p} each month?",
         "answer": f"{fee} euros"},
        {"title": "Security badge",
         "fact": f"Badges for {{o}} are issued at reception on floor {floor}. A lost badge must be reported within 2 hours to security desk {desk}.",
         "literal": "Which floor issues security badges in {o}?",
         "para": "Where do I pick up my access card at {p}?",
         "exact": f"Where is security desk {desk}?",
         "answer": f"floor {floor}"},
        {"title": "IT support",
         "fact": f"IT support for {{o}} is on extension {ext}, staffed from {hours}. Urgent outages go to the on-call engineer.",
         "literal": "What is the IT support extension for {o}?",
         "para": "Which number do I dial for the helpdesk at {p}?",
         "exact": f"Which office's IT support uses extension {ext}?",
         "answer": str(ext)},
        {"title": "Travel",
         "fact": f"Staff travelling to {{o}} may book up to {nights} hotel nights per trip, with a nightly limit of {rate} euros.",
         "literal": "What is the hotel nightly limit for trips to {o}?",
         "para": "How much can I spend on accommodation per night on a business trip to {p}?",
         "answer": f"{rate} euros"},
        {"title": "Equipment",
         "fact": f"Engineers at {{o}} receive a {model}, replaced every {years} years. Monitors and docks are ordered through the IT portal.",
         "literal": "Which laptop do engineers at {o} receive?",
         "para": "What work computer will I get as a developer at {p}?",
         "answer": model},
        {"title": "Public holidays",
         "fact": f"The {{o}} office observes {days} public holidays a year, including {extra}. The holiday calendar is published each December.",
         "literal": "How many public holidays does the {o} office observe?",
         "para": "How many days off for national holidays do staff at {p} get?",
         "answer": str(days)},
    ]


BOILERPLATE = ("This page is part of the company handbook. Policies apply to all permanent and fixed-term "
               "staff. Questions about this policy go to the People team. The handbook is reviewed every year.")


def build(seed: int = 7):
    rng = random.Random(seed)
    pages, questions = [], []
    for office, para in OFFICES.items():
        for t in topics(rng):
            pages.append((f"{office}: {t['title']}", t["fact"].format(o=office)))
            page = len(pages)
            questions.append({"q": t["literal"].format(o=office), "page": page, "kind": "literal"})
            questions.append({"q": t["para"].format(p=para), "page": page, "kind": "paraphrase"})
            if "exact" in t:  # a code or number only this page contains: the case keyword search is for
                questions.append({"q": t["exact"], "page": page, "kind": "exact"})
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for i, (title, body) in enumerate(pages, 1):
        c.setFont("Helvetica-Bold", 16)
        c.drawString(60, 780, title)
        c.setFont("Helvetica", 11)
        y = 750
        for text in (body, BOILERPLATE):
            line = ""
            for word in text.split():
                if c.stringWidth(line + word, "Helvetica", 11) > 470:
                    c.drawString(60, y, line)
                    y -= 16
                    line = ""
                line += word + " "
            c.drawString(60, y, line)
            y -= 28
        c.drawString(60, 40, f"Handbook page {i}")
        c.showPage()
    c.save()
    return buf.getvalue(), questions


CONFIGS = {
    "Vector only": {"hybrid": False, "rerank": False},
    "Vector + cross-encoder rerank": {"hybrid": False, "rerank": True},
    "Hybrid (BM25 + vector, RRF)": {"hybrid": True, "rerank": False},
    "Hybrid + cross-encoder rerank": {"hybrid": True, "rerank": True},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", default=None, help="write the results as JSON here")
    args = ap.parse_args()

    h = {"x-internal-key": args.key, "x-user-id": "eval-bench"}  # eval users skip the daily cap
    c = httpx.Client(base_url=args.api, headers=h, timeout=600)
    pdf, questions = build()

    doc = c.post("/v1/documents", files={"file": ("handbook-40p.pdf", pdf, "application/pdf")}).json()
    doc_id = doc["doc_id"]
    t0 = time.time()
    while doc["state"] == "processing":
        time.sleep(1)
        doc = c.get(f"/v1/documents/{doc_id}").json()
    assert doc["state"] == "ready", doc
    print(f"Indexed {doc['pages']} pages into {doc['chunks']} chunks ({time.time() - t0:.1f}s)\n")

    # warm the models so the first configuration isn't charged for loading them
    c.post("/v1/chat", json={"question": "warm up", "doc_ids": [doc_id],
                             "options": {"hybrid": True, "rerank": True}})

    results = {}
    for name, opts in CONFIGS.items():
        rows = []
        for q in questions:
            t = time.perf_counter()
            res = c.post("/v1/chat", json={"question": q["q"], "doc_ids": [doc_id],
                                           "options": {**opts, "use_retry": False}}).json()
            ms = (time.perf_counter() - t) * 1000
            pages = list(dict.fromkeys(hit["page"] for hit in res.get("retrieved", [])))
            rank = pages.index(q["page"]) + 1 if q["page"] in pages else None
            rows.append({**q, "rank": rank, "ms": ms})
        results[name] = rows

    def summary(rows):
        n = len(rows)
        lat = sorted(r["ms"] for r in rows)
        return {
            "hit1": sum(r["rank"] == 1 for r in rows) / n,
            "hit5": sum(r["rank"] is not None for r in rows) / n,
            "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
            "p50_ms": statistics.median(lat),
            "p95_ms": lat[int(0.95 * (n - 1))],
        }

    kinds = ("literal", "paraphrase", "exact")
    counts = ", ".join(f"{sum(q['kind'] == k for q in questions)} {k}" for k in kinds)
    print(f"{len(questions)} questions over {doc['pages']} look-alike pages ({counts})\n")
    print(f"{'Configuration':32} {'Hit@1':>7} {'Hit@5':>7} {'MRR':>6} {'p50':>8} {'p95':>8}")
    report = {}
    for name, rows in results.items():
        s = summary(rows)
        report[name] = {"all": s, **{k: summary([r for r in rows if r["kind"] == k]) for k in kinds}}
        print(f"{name:32} {s['hit1']:7.1%} {s['hit5']:7.1%} {s['mrr']:6.3f} "
              f"{s['p50_ms']:6.0f}ms {s['p95_ms']:6.0f}ms")
    for k in kinds:
        print(f"\n{k.capitalize()} questions only:")
        for name in results:
            s = report[name][k]
            print(f"{name:32} {s['hit1']:7.1%} {s['hit5']:7.1%} {s['mrr']:6.3f}")

    c.delete(f"/v1/documents/{doc_id}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"report": report, "rows": results}, f, indent=2)


if __name__ == "__main__":
    main()
