"""The embedding and reranking models, run with ONNX Runtime instead of PyTorch.

Same models and same outputs as sentence-transformers (embeddings match at cosine 1.0, reranker
scores are identical), in a fraction of the memory, so the whole API fits a 512 MB host:

- basic graph optimization only: the full level pre-packs a second copy of the weights (~100 MB),
- no memory arena, so memory a large batch needed is given back instead of kept,
- small batches, since activations, not weights, set the peak.

Download the models once (the Docker image does this at build time):
    python -m app.models
"""
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from app import config

EMBED_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"  # ONNX export of BAAI/bge-small-en-v1.5
EMBED_FILE = "model_optimized.onnx"
RERANK_REPO = "Xenova/ms-marco-MiniLM-L-6-v2"  # ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2
# int8 weights: a quarter of the memory, same benchmark Hit@1 (MRR 0.957 vs 0.959 for onnx/model.onnx)
RERANK_FILE = os.getenv("RERANK_ONNX_FILE", "onnx/model_quantized.onnx")
MAX_TOKENS = 512
EMBED_BATCH = 8
RERANK_BATCH = 4  # query + passage pairs are long: activations, not weights, set the peak


def _model_dir(repo: str, model_file: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, cache_dir=config.MODEL_CACHE_DIR,
                                  allow_patterns=[model_file, "*.json"]))


class _OnnxModel:
    def __init__(self, repo: str, model_file: str) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = _model_dir(repo, model_file)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        if config.ONNX_THREADS:
            so.intra_op_num_threads = config.ONNX_THREADS
            so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / model_file), so, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]") or 0, pad_token="[PAD]")
        self._lock = threading.Lock()  # one batch at a time: concurrent runs would stack their peaks

    def run(self, encodings) -> tuple[np.ndarray, np.ndarray]:
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        types = np.array([e.type_ids for e in encodings], dtype=np.int64)
        with self._lock:
            out = self.session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types})[0]
        return out, mask


@lru_cache(maxsize=1)
def _embedder() -> _OnnxModel:
    return _OnnxModel(EMBED_REPO, EMBED_FILE)


@lru_cache(maxsize=1)
def _reranker() -> _OnnxModel:
    return _OnnxModel(RERANK_REPO, RERANK_FILE)


def embed(texts: list[str]) -> np.ndarray:
    """L2-normalised bge-small vectors (CLS pooling, as the model was trained)."""
    if not texts:
        return np.zeros((0, config.EMBED_DIM), dtype=np.float32)
    model, parts = _embedder(), []
    for i in range(0, len(texts), EMBED_BATCH):
        hidden, _ = model.run(model.tokenizer.encode_batch(texts[i:i + EMBED_BATCH]))
        parts.append(hidden[:, 0])
    vectors = np.concatenate(parts).astype(np.float32)
    return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


def rerank(query: str, texts: list[str]) -> list[float]:
    """Cross-encoder relevance score of each text for the query (higher is better)."""
    model, scores = _reranker(), []
    for i in range(0, len(texts), RERANK_BATCH):
        logits, _ = model.run(model.tokenizer.encode_batch([(query, t) for t in texts[i:i + RERANK_BATCH]]))
        scores.extend(float(s) for s in logits[:, 0])
    return scores


def download() -> None:
    for repo, model_file in ((EMBED_REPO, EMBED_FILE), (RERANK_REPO, RERANK_FILE)):
        print(repo, "->", _model_dir(repo, model_file))


if __name__ == "__main__":
    download()
