# QG-MFIR

Minimal implementation for *Multi-field gating fusion and hybrid metric for industrial short text retrieval*.

The code covers the Chinese work-order pipeline, from field preparation and contrastive sampling to gated encoding, hybrid ranking and relevance evaluation. The examples contain **300 fictional historical records and 60 fictional later records**. The example dictionary is synthetic too. No enterprise text, model trained on enterprise data, or key linking the examples to real work orders is distributed.

## Quick start

Run the commands from the repository root. With Python 3.11, the first command needs only the standard library.

```sh
python prepare.py
```

This prints the split counts, an anchor–positive–negative example and the positions of same-label negatives in an example batch.

| Synthetic subset | Records | Purpose |
|---|---:|---|
| Training | 240 | Retrieval corpus and training pairs |
| Validation | 30 | Validation loss and the fusion-weight sweep |
| Held-out queries | 30 | Within-domain retrieval |
| A | 60 | Later queries against the 240 historical training records |
| B | 48 | Closed subset of A, with each query excluded from its own returned list |

B has 48 eligible L1 queries, 40 eligible L2 queries and 42 eligible L3 queries. It is a subset, not an extra source of records.

For the neural demo, install the dependencies in a separate Python 3.11 environment. CPU is the default.

```sh
python -m pip install -r requirements.txt
python run.py demo
```

The demo takes one optimizer step on eight synthetic anchors, then prints the three highest-ranked cases for a synthetic query. It does not save a checkpoint. The first run downloads [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) at the pinned revision or uses a cached copy. For an offline run, pass a local SentenceTransformer directory with `--model PATH`. The example scores illustrate the code path and do not estimate the paper's benchmark performance.

## Train and evaluate

The following commands use a new directory outside the source tree. The example uses one epoch so that the entire workflow can be tried on a CPU. Use a new output path for each run. The trainer will refuse to overwrite a checkpoint.

```sh
python prepare.py --output ../qgmfir-example/splits
python run.py train --data ../qgmfir-example/splits --checkpoint ../qgmfir-example/synthetic.pt --epochs 1 --seed 42
python run.py validation --data ../qgmfir-example/splits --checkpoint ../qgmfir-example/synthetic.pt
python run.py evaluate --data ../qgmfir-example/splits --checkpoint ../qgmfir-example/synthetic.pt
python run.py A --data ../qgmfir-example/splits --checkpoint ../qgmfir-example/synthetic.pt
python run.py B --data ../qgmfir-example/splits --checkpoint ../qgmfir-example/synthetic.pt
```

Use `--device cuda` with a compatible PyTorch installation. Omit `--epochs 1` to use the main training schedule. Validation scans the dense weight from 0.0 to 1.0 in steps of 0.1. Evaluation uses the value selected for the paper, 0.9, regardless of the best value on the synthetic example.

## Code and inputs

| File | Contents |
|---|---|
| [prepare.py](prepare.py) | Cleaning, splitting, sampling and post-retrieval judgments |
| [core.py](core.py) | Shared encoder, gate, InfoNCE loss and BM25 |
| [run.py](run.py) | Training, checkpointing, validation and ranking |
| [examples/historical.json](examples/historical.json) | Historical work-order examples in Chinese |
| [examples/later.json](examples/later.json) | Later examples with explicit closure fields |
| [examples/dictionary.txt](examples/dictionary.txt) | Illustrative headwords and variants for the concatenation branch |

The input is a JSON array or an object with a `RECORDS` array. Record IDs should be strings. Only the first four fields below are passed to the gate.

| Field | Role |
|---|---|
| `equipment_specialty` | Specialty text and the constraint for explicit negative sampling |
| `equipment_description` | Equipment description |
| `defect_description` | Description of the reported fault |
| `defect_phenomenon` | Broad phenomenon reported with the work order |
| `defect_phenomenon_concrete` | Specific phenomenon subcategory used for supervision and L1 evaluation |
| `defect_id` | Record identity for positive selection and self-exclusion |
| `equipment_tag` | Additional deduplication key in the later export |
| `defect_state`, `project_state`, `notice_state` | Eligibility for the closed subset |
| `fault_location_concrete`, `fault_mechanism_concrete` | Existing closure codes used only to evaluate the returned cases |

### How to interpret a sampling collision

An explicit positive has the same subcategory as the anchor and a different ID. An anchor with no eligible positive is paired with itself. An explicit negative is sampled uniformly from the same specialty and a different subcategory. If this pool is empty, the implementation falls back to a random training record.

For a batch of B anchors, the first B columns contain the positives and the next B contain the explicit negatives. Query i targets column i. A collision occurs if any other candidate for that query has the same subcategory. The loss uses all 2B columns without a per-query class mask. `collision_columns` only reports such entries. A shared equipment identifier does not by itself indicate a collision.

### Model and inference settings

- The two towers share one multilingual SentenceTransformer with masked mean pooling. Each field vector is normalized, and a two-layer gate with tanh and softmax assigns weights to the four fields. The weighted sum is normalized again.
- Main model settings: batch size 32, InfoNCE temperature 0.07, AdamW with initial learning rate 1e-5, cosine annealing to 1e-7, 15 epochs at most and early stopping after 3 epochs without improved validation loss. Validation loss uses a random training negative. The three study seeds were 42, 43 and 44.
- Faiss inner-product search on normalized representations supplies up to 200 candidates. BM25 uses Chinese characters, alphanumeric blocks and adjacent token pairs, with k1 = 1.5 and b = 0.75. BM25 scores are min–max normalized within each candidate set. A constant BM25 score gives zero sparse contribution.
- The final score is 0.9 × cosine similarity + 0.1 × normalized BM25. Hit@1, Hit@5, Hit@10 and MRR use the returned list of up to ten items. A miss contributes zero to MRR. For B, the query itself is removed from the returned list before scoring.
- L1 requires subcategory equality. L2 adds a location match to L1. L3 independently adds a mechanism match to L1. Empty codes and codes containing 其他 or 其它 exclude a query only from the corresponding criterion.

## Study data and reproducibility limits

**Historical data.** The preparer removes reply suffixes matching `_?新回复[:：].*`, trims whitespace, drops empty descriptions and keeps the first occurrence of each exact cleaned description. The study used 47,027 records split into 37,622 training, 4,703 validation and 4,702 test records. The bundled synthetic split is a separate 80/10/10 example with seed 42.

**Dictionary.** Each line contains a headword followed by space-separated variants. In the short-text branch used for concatenation, Jieba segments the defect or equipment description. For at most two tokens, the code appends variants for exact headword matches and the field context 设备缺陷 or 工业设备, preserving the first occurrence of each addition. The gated encoder reads the four original fields without this expansion. The demonstration dictionary cannot reproduce exact expansions from the original dictionary.

**Later records.** The study used a January–August 2026 export with 18,955 rows. The preprocessing retained 17,168 nonempty, nondeleted records. It collapsed whitespace for matching, retained the first occurrence per description and equipment-tag pair (16,794), then excluded 1,278 records matching descriptions in any historical split. This left 15,516 queries for A. Set B included 9,053 work orders from set A that met all three status requirements for maintenance closure. The eligible counts for L1, L2 and L3 were 9,053, 6,847 and 8,018.

**Scope.** This minimal release includes the main Chinese pipeline and the synthetic demonstration. It excludes the proprietary corpus, original dictionary, historical split manifest, trained weights, comparison-system runs and the separate English vehicle-complaint study. Reconstructing the original scores requires the corresponding data and run artifacts.

Researchers who already have authorized access to the original splits may use `train.json`, `val.json`, `test.json`, `A.json` and `B.json` in a directory passed to `--data`. The optional `prepare.py --snapshot HISTORY.json --manifest POSITIONS.json --later LATER.json --output FOLDER` route requires the same final historical snapshot and a matching positions file. Each of its `train`, `val` and `test` arrays holds zero-based positions after sorting records by the SHA-256 digest of the UTF-8 cleaned description. This route replays an existing split. The count check alone does not establish snapshot identity.

Keep authorized data, outputs and checkpoints outside this repository.
