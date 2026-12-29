"""Day 1: embed 10 sentences and search them. Check that the closest sentence makes sense.

    python scripts/day1_similarity.py "how do plants make food?"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.models import embed  # noqa: E402
from app.store import BGE_QUERY_PREFIX  # noqa: E402

SENTENCES = [
    "Photosynthesis turns sunlight, water and carbon dioxide into sugar.",
    "The Eiffel Tower is in Paris.",
    "Python is a popular programming language.",
    "A cat sleeps for about 15 hours a day.",
    "Interest rates affect how much a mortgage costs.",
    "The heart pumps blood around the body.",
    "Football is played with eleven players per side.",
    "Rust prevents memory errors at compile time.",
    "Mount Everest is the highest mountain above sea level.",
    "Bread rises because yeast produces carbon dioxide.",
]

docs = embed(SENTENCES)
query = sys.argv[1] if len(sys.argv) > 1 else "how do plants make food?"
q = embed([BGE_QUERY_PREFIX + query])[0]

scores = docs @ q  # cosine similarity, since vectors are normalized
print(f"Query: {query}\n")
for i in scores.argsort()[::-1][:5]:
    print(f"{scores[i]:.3f}  {SENTENCES[i]}")
