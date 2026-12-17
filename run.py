"""Minimal training and retrieval driver for the Chinese QG-MFIR system."""

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import faiss  # Load before PyTorch on Windows.
import numpy as np
import torch
from core import _SPECIALTY_PREFIX, BM25Scorer, GatedRetriever, info_nce_loss
from prepare import (
    LABEL,
    expand,
    index_records,
    read_json,
    relevance,
    sample_pair,
    synthetic_split,
    text,
)
from torch.utils.data import DataLoader

BASE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BASE_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
BATCH, EPOCHS, PATIENCE = 32, 15, 3
ALPHA, TOP_N = 0.9, 200


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate(batch):
    return batch


def loss(model, batch, train, index, validation=False):
    if validation:
        pos, neg = [], []
        by_label = index[0]
        for q in batch:
            pool = by_label.get(q[LABEL], [])
            pos.append(random.choice(pool) if pool else q)
            neg.append(random.choice(train))
    else:
        pos, neg = zip(*(sample_pair(q, train, index) for q in batch))
    vectors = [model.encode_batch(rows) for rows in (batch, pos, neg)]
    return info_nce_loss(*vectors, temperature=0.07)


def fit(model, train, val, checkpoint, epochs=EPOCHS):
    """Fine-tune the shared encoder and gate. Save only improvements in validation loss."""
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        raise FileExistsError("Supply a new checkpoint path.")
    index = index_records(train)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-7)
    loader = DataLoader(train, batch_size=BATCH, shuffle=True, collate_fn=collate)
    best, stale = float("inf"), 0
    for epoch in range(epochs):
        model.train()
        for batch in loader:
            value = loss(model, batch, train, index)
            value.backward()
            opt.step()
            opt.zero_grad()
        schedule.step()
        model.eval()
        with torch.no_grad():
            validation = DataLoader(val, batch_size=BATCH, collate_fn=collate)
            mean = np.mean(
                [loss(model, batch, train, index, True).item() for batch in validation]
            )
        print(f"Epoch {epoch} validation loss {mean:.6f}")
        if mean < best:
            best, stale = mean, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= PATIENCE:
                break


def sparse_text(record):
    fields = [
        text(record, k)
        for k in ("defect_description", "equipment_description", "defect_phenomenon")
    ]
    spec = text(record, "equipment_specialty").strip()
    if spec:
        fields.append(_SPECIALTY_PREFIX + spec)
    return " ".join(v for v in fields if v)


def normalize(scores):
    """Within-query min-max scaling with a zero contribution for tied BM25 scores."""
    lo, hi = scores.min(), scores.max()
    return (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)


def encode(model, rows):
    model.eval()
    return np.ascontiguousarray(
        np.concatenate(
            [model.inference_encode(rows[i : i + 64]) for i in range(0, len(rows), 64)]
        ),
        dtype=np.float32,
    )


def scores(model, corpus, queries):
    """Yield dense candidates, cosine similarities and rescaled BM25 scores per query."""
    vectors = encode(model, corpus)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    bm = BM25Scorer([sparse_text(x) for x in corpus], k1=1.5, b=0.75, token_mode="char")
    query_vectors = vectors if corpus is queries else encode(model, queries)
    for q, vec in zip(queries, query_vectors):
        _, ids = index.search(vec.reshape(1, -1), min(len(corpus), TOP_N * 10))
        cand = [int(i) for i in ids[0] if i >= 0][:TOP_N]
        dense = np.asarray([float(np.dot(vectors[i], vec)) for i in cand])
        sparse = normalize(bm.score_batch(sparse_text(q), cand))
        yield q, cand, dense, sparse


def order(candidates, dense, sparse, alpha):
    mixed = alpha * dense + (1 - alpha) * sparse
    indices = sorted(range(len(candidates)), key=lambda i: -mixed[i])[:10]
    return [(candidates[i], mixed[i]) for i in indices]


def evaluate(model, corpus, queries, mode, alphas):
    """Return the first relevant rank (0 for misses) for each eligible query."""
    if not corpus or not queries:
        raise ValueError("The corpus and query list must be nonempty.")
    levels = 3 if mode == "B" else 1
    hits = {alpha: [[] for _ in range(levels)] for alpha in alphas}
    for q, cand, dense, sparse in scores(model, corpus, queries):
        for alpha in alphas:
            selected = [corpus[i] for i, _ in order(cand, dense, sparse, alpha)]
            if mode == "B":
                # Follow the study protocol: omit the query from the returned list.
                selected = [x for x in selected if x["defect_id"] != q["defect_id"]]
            if not selected:
                continue
            judgments = [relevance(q, x) for x in selected]
            for level in range(levels):
                if judgments[0][level] is None:
                    continue
                first = next((i for i, flags in enumerate(judgments, 1) if flags[level]), 0)
                hits[alpha][level].append(first)
    return hits


def summarize(ranks):
    if not ranks:
        return "no eligible queries"
    n = len(ranks)
    hit = [sum(0 < r <= k for r in ranks) / n for k in (1, 5, 10)]
    mrr = sum(1 / r for r in ranks if r) / n
    return f"n={n}, Hit@1/5/10={hit[0]:.4%}/{hit[1]:.4%}/{hit[2]:.4%}, MRR@10={mrr:.6f}"


def demo(model):
    """Run one update on fictional records and then retrieve three example matches."""
    data = synthetic_split()
    train = data["train"]
    print("Synthetic example only. The model is updated in memory and is not saved.")
    print(
        "Dictionary expansion in the concatenation branch:",
        expand("振动", "defect_description"),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model.train()
    value = loss(model, train[:8], train, index_records(train))
    value.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print(f"InfoNCE for one illustrative batch: {value.item():.4f}")
    query = data["A"][0]
    _, candidates, dense, sparse = next(scores(model, train, [query]))
    print("Query:", query["defect_description"].strip())
    print(f"{len(candidates)} dense candidates. Top 3 at alpha={ALPHA}:")
    for i, score in order(candidates, dense, sparse, ALPHA)[:3]:
        print(f"{train[i]['defect_id']}  {score:.4f}  {train[i]['defect_description']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["demo", "train", "validation", "evaluate", "A", "B"])
    ap.add_argument("--model", default=BASE, help="Pretrained model ID or local base directory")
    ap.add_argument("--data", type=Path, help="Directory produced by prepare.py")
    ap.add_argument(
        "--checkpoint", type=Path, help="New output for train or trusted input for evaluation"
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, help="Training only. The study default is 15.")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    args = ap.parse_args()
    if args.action != "demo" and (args.data is None or args.checkpoint is None):
        ap.error("All actions except demo require --data and --checkpoint.")
    if args.epochs is not None and (args.action != "train" or args.epochs <= 0):
        ap.error("--epochs must be positive and is valid only for train.")
    if args.action == "demo" and (args.data or args.checkpoint):
        ap.error("The demo uses only the supplied synthetic records and saves no files.")
    if args.action == "train" and args.checkpoint.exists():
        ap.error("Choose a new checkpoint location.")
    if args.action not in ("train", "demo") and not args.checkpoint.is_file():
        ap.error("The supplied checkpoint does not exist.")
    seed_all(args.seed)
    revision = BASE_REVISION if args.model == BASE else None
    model = GatedRetriever(args.model, device=args.device, revision=revision).to(args.device)
    if args.action == "demo":
        return demo(model)

    def read(name):
        return read_json(args.data / (name + ".json"))

    if args.action == "train":
        return fit(model, read("train"), read("val"), args.checkpoint, args.epochs or EPOCHS)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    )
    name = {"validation": "val", "evaluate": "test"}.get(args.action, args.action)
    queries = read(name)
    corpus = queries if name == "B" else read("train")
    alphas = [i / 10 for i in range(11)] if name == "val" else [ALPHA]
    for alpha, results in evaluate(model, corpus, queries, name, alphas).items():
        for k, ranks in enumerate(results, 1):
            print(f"{name} alpha={alpha} L{k}", summarize(ranks))


if __name__ == "__main__":
    main()
