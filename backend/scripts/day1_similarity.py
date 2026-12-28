"""Day 1: embed 10 sentences and search them. Check that the closest sentence makes sense.

    python scripts/day1_similarity.py "how do plants make food?"
"""
import sys

from sentence_transformers import SentenceTransformer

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

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
docs = model.encode(SENTENCES, normalize_embeddings=True)
query = sys.argv[1] if len(sys.argv) > 1 else "how do plants make food?"
q = model.encode("Represent this sentence for searching relevant passages: " + query, normalize_embeddings=True)

scores = docs @ q  # cosine similarity, since vectors are normalized
print(f"Query: {query}\n")
for i in scores.argsort()[::-1][:5]:
    print(f"{scores[i]:.3f}  {SENTENCES[i]}")
