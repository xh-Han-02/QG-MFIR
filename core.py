"""Shared encoder, four-field gate, batch InfoNCE and candidate BM25 scoring."""

import math
import re
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch import nn

_SPECIALTY_PREFIX = "专业:"


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class QuadGatedFusion(nn.Module):
    """Four-way gate operating on field embeddings."""

    def __init__(self, hidden_size):
        super().__init__()
        self.gate_layer = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 4),
            nn.Softmax(dim=-1),
        )

    def forward(self, s_emb, e_emb, d_emb, p_emb):
        combined = torch.cat([s_emb, e_emb, d_emb, p_emb], dim=-1)
        weights = self.gate_layer(combined)
        fused_emb = (
            weights[:, 0:1] * s_emb
            + weights[:, 1:2] * e_emb
            + weights[:, 2:3] * d_emb
            + weights[:, 3:4] * p_emb
        )
        return fused_emb, weights


class GatedRetriever(nn.Module):
    """Shared sentence encoder and a single field gate for both towers."""

    def __init__(self, base_model_path, device=None, revision=None):
        super().__init__()
        self.encoder = SentenceTransformer(base_model_path, device=device, revision=revision)
        if hasattr(self.encoder, "get_embedding_dimension"):
            self.hidden_size = self.encoder.get_embedding_dimension()
        else:
            self.hidden_size = self.encoder.get_sentence_embedding_dimension()
        self.fusion = QuadGatedFusion(self.hidden_size)

    def get_embeddings(self, texts):
        """Pool tokens with the SentenceTransformer and normalize each field vector."""
        features = self.encoder.tokenize(texts)
        features = {
            k: v.clone().to(self.encoder.device) if isinstance(v, torch.Tensor) else v
            for k, v in features.items()
        }
        out = self.encoder(features)
        emb = out["sentence_embedding"]
        return F.normalize(emb, p=2, dim=1)

    def encode_batch(self, records):
        s_txt = [f"{_SPECIALTY_PREFIX}{r.get('equipment_specialty', '')}" for r in records]
        e_txt = [r.get("equipment_description", "") for r in records]
        d_txt = [r.get("defect_description", "") for r in records]
        p_txt = [r.get("defect_phenomenon", "") for r in records]
        s_emb = self.get_embeddings(s_txt)
        e_emb = self.get_embeddings(e_txt)
        d_emb = self.get_embeddings(d_txt)
        p_emb = self.get_embeddings(p_txt)
        fused_vec, _ = self.fusion(s_emb, e_emb, d_emb, p_emb)
        return F.normalize(fused_vec, p=2, dim=1)

    @torch.no_grad()
    def inference_encode(self, records):
        self.eval()
        s_txt = [f"{_SPECIALTY_PREFIX}{r.get('equipment_specialty', '')}" for r in records]
        e_txt = [r.get("equipment_description", "") for r in records]
        d_txt = [r.get("defect_description", "") for r in records]
        p_txt = [r.get("defect_phenomenon", "") for r in records]
        s_emb = self.encoder.encode(
            s_txt, show_progress_bar=False, convert_to_tensor=True, normalize_embeddings=True
        )
        e_emb = self.encoder.encode(
            e_txt, show_progress_bar=False, convert_to_tensor=True, normalize_embeddings=True
        )
        d_emb = self.encoder.encode(
            d_txt, show_progress_bar=False, convert_to_tensor=True, normalize_embeddings=True
        )
        p_emb = self.encoder.encode(
            p_txt, show_progress_bar=False, convert_to_tensor=True, normalize_embeddings=True
        )
        fused_vec, _ = self.fusion(s_emb, e_emb, d_emb, p_emb)
        return F.normalize(fused_vec, p=2, dim=1).cpu().numpy()


def info_nce_loss(a_vec, p_vec, h_vec, temperature=0.07):
    """Score each anchor against B positives and B explicit negatives."""
    a = F.normalize(a_vec, p=2, dim=1)
    p = F.normalize(p_vec, p=2, dim=1)
    h = F.normalize(h_vec, p=2, dim=1)
    # The first B columns are the positives, with the diagonal as targets.
    # The remaining B columns are the explicit negatives. No class mask is used.
    neg_pool = torch.cat([p, h], dim=0)
    logits = torch.matmul(a, neg_pool.T) / temperature
    labels = torch.arange(len(a)).to(a.device)
    return F.cross_entropy(logits, labels)


def _sparse_tokens(text, mode="word"):
    if mode == "char":
        pieces = re.findall("[\\u4e00-\\u9fff]|[A-Za-z0-9]+", text)
        toks = [p if len(p) == 1 else p.lower() for p in pieces]
        return toks + [toks[i] + toks[i + 1] for i in range(len(toks) - 1)]
    return tokenize(text)


class BM25Scorer:
    """Fit IDF to the corpus, then score just the dense candidates per query."""

    def __init__(self, documents, k1=1.5, b=0.75, token_mode="word"):
        self.k1 = k1
        self.b = b
        self.token_mode = token_mode
        self.N = len(documents)
        self.doc_tokens = [_sparse_tokens(doc, token_mode) for doc in documents]
        self.doc_lengths = np.array([len(tokens) for tokens in self.doc_tokens])
        self.avgdl = np.mean(self.doc_lengths) if self.N > 0 else 1.0
        df = Counter()
        for tokens in self.doc_tokens:
            for word in set(tokens):
                df[word] += 1
        self.idf = {}
        for word, n in df.items():
            self.idf[word] = math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

    def score_batch(self, query_text, candidate_indices):
        query_tokens = _sparse_tokens(query_text, self.token_mode)
        query_tf = Counter(query_tokens)
        scores = np.zeros(len(candidate_indices), dtype=np.float64)
        for i, doc_idx in enumerate(candidate_indices):
            doc_tf = Counter(self.doc_tokens[doc_idx])
            doc_len = self.doc_lengths[doc_idx]
            s = 0.0
            for word in query_tf:
                if word not in self.idf:
                    continue
                f = doc_tf.get(word, 0)
                numerator = f * (self.k1 + 1)
                denominator = f + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                s += self.idf[word] * numerator / denominator
            scores[i] = s
        return scores
