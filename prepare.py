"""Prepare work orders, construct contrastive pairs and score relevance labels."""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = (
    "equipment_specialty",
    "equipment_description",
    "defect_description",
    "defect_phenomenon",
)
LABEL = "defect_phenomenon_concrete"
LOC = "fault_location_concrete"
MECH = "fault_mechanism_concrete"
REPLY = re.compile(r"_?新回复[:：].*")
OTHER = re.compile(r"其它|其他")
SPLITS = ("train", "val", "test")


def read_json(path, *, nhtsa=False):
    records = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    rows = records["RECORDS"] if isinstance(records, dict) else records
    # The NHTSA v2 export has these metadata columns even after field mapping.
    # COMPDESC is assigned after submission. Keep the label for scoring, never as input.
    if nhtsa or (rows and {"date_a", "mfr", "model"} <= rows[0].keys()):
        for row in rows:
            row["defect_phenomenon"] = ""
    return rows


def read_nhtsa_splits(directory):
    """Apply the same input mask to training, validation, corpus and test queries."""
    result = {}
    for name in SPLITS:
        path = directory / f"{name}_dataset.json"
        if not path.is_file():
            path = directory / f"{name}.json"
        rows = read_json(path, nhtsa=True)
        if not rows or any(LABEL not in row for row in rows):
            raise ValueError(f"{path.name} must contain labeled NHTSA records.")
        result[name] = rows
    return result


def text(row, key):
    value = row.get(key)
    return "" if value is None else str(value)


def clean_primary(rows):
    """Use the first occurrence of each exact description after reply removal and trimming."""
    seen = set()
    for row in rows:
        desc = REPLY.sub("", text(row, "defect_description")).strip()
        if not desc or desc in seen:
            continue
        seen.add(desc)
        item = {k: text(row, k) for k in ("defect_id", *FIELDS, LABEL)}
        item["defect_description"] = desc
        yield item


def split_snapshot(cleaned, manifest):
    """Exact order replay for the same final 47,027 cleaned records only."""
    rows = list(cleaned)
    if len(rows) != 47027:
        raise ValueError(
            "Expected the final 47,027-record snapshot. Use demo for synthetic input."
        )
    rows.sort(key=lambda x: hashlib.sha256(x["defect_description"].encode("utf-8")).digest())
    positions = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if [len(positions[k]) for k in SPLITS] != [37622, 4703, 4702] or sorted(
        i for key in SPLITS for i in positions[key]
    ) != list(range(len(rows))):
        raise ValueError("Invalid manifest")
    return {key: [rows[i] for i in positions[key]] for key in SPLITS}


def dictionary():
    terms = {}
    for line in (
        (ROOT / "examples" / "dictionary.txt").read_text(encoding="utf-8-sig").splitlines()
    ):
        parts = line.split()
        if len(parts) >= 2:
            terms[parts[0]] = parts[1:]
    return terms


def expand(value, field):
    """Chinese short-text branch of the concatenation pipeline only."""
    import jieba

    if not value.strip():
        return ""
    tokens = jieba.lcut(value)
    if len(tokens) > 2:
        return value
    lex = dictionary()
    words = [value.strip()] + [v for token in tokens for v in lex.get(token, [])]
    context = {"defect_description": "设备缺陷", "equipment_description": "工业设备"}
    if field in context:
        words.append(context[field])
    return " ".join(dict.fromkeys(words))


def normalized(value):
    return re.sub(r"\s+", " ", value.strip())


def later_sets(rows, history):
    """January-August export preselected by reporting date. Preserve original text for encoding."""
    previous = {normalized(text(x, "defect_description")) for x in history}
    seen, a, b = set(), [], []
    for x in rows:
        desc = normalized(REPLY.sub("", text(x, "defect_description").strip()))
        key = (desc, text(x, "equipment_tag"))
        if not desc or x.get("defect_state") == "删除" or key in seen:
            continue
        seen.add(key)
        if desc in previous:
            continue
        keep = {k: text(x, k) for k in ("defect_id", *FIELDS, LABEL, LOC, MECH)}
        a.append(keep)
        if (x.get("defect_state"), x.get("project_state"), x.get("notice_state")) == (
            "缺陷消除",
            "项目完成",
            "完成",
        ):
            b.append(keep)
    return tuple(sorted(g, key=lambda x: x["defect_id"]) for g in (a, b))


def eligible(row, key):
    v = text(row, key)
    return bool(v) and not OTHER.search(v)


def relevance(query, result):
    """Return None for criteria outside their query-specific denominators."""
    same = text(query, LABEL) == text(result, LABEL)

    def extra(k):
        if not eligible(query, k):
            return None
        return same and text(query, k) == text(result, k)

    return same, extra(LOC), extra(MECH)


def index_records(records):
    by_label, by_specialty = defaultdict(list), defaultdict(list)
    for x in records:
        by_label[x[LABEL]].append(x)
        by_specialty[x["equipment_specialty"]].append(x)
    return by_label, by_specialty


def sample_pair(q, train, index, rng=random):
    """Select a positive and an explicit negative for a single anchor.

    The original training fallback uses the anchor as a positive for singleton
    classes and a random training record when the specialty pool is empty.
    Diagnostic location and mechanism codes never enter this function.
    """
    by_label, by_specialty = index
    pos = [x for x in by_label[q[LABEL]] if x["defect_id"] != q["defect_id"]]
    p = rng.choice(pos) if pos else q
    pool = [x for x in by_specialty[q["equipment_specialty"]] if x[LABEL] != q[LABEL]]
    h = rng.choice(pool) if pool else rng.choice(train)
    return p, h


def collision_columns(queries, positives, negatives):
    """Diagnostic only. No mask is applied to the loss."""
    candidates = positives + negatives
    return [
        [j for j, x in enumerate(candidates) if j != i and x[LABEL] == q[LABEL]]
        for i, q in enumerate(queries)
    ]


def synthetic_split():
    """Partition only the bundled fictional examples. Never re-split a study snapshot."""
    examples = ROOT / "examples"
    historical = list(clean_primary(read_json(examples / "historical.json")))
    later = read_json(examples / "later.json")
    rng = random.Random(42)
    rng.shuffle(historical)
    if len(historical) != 300:
        raise ValueError(
            "The supplied synthetic example requires 300 unique historical records."
        )
    a, b = later_sets(later, historical)
    return {
        "train": historical[:240],
        "val": historical[240:270],
        "test": historical[270:],
        "A": a,
        "B": b,
    }


def describe(sets):
    for key, rows in sets.items():
        print(f"{key}: {len(rows)} records")
    if "B" in sets:
        rows = sets["B"]
        sizes = [len(rows)] + [sum(eligible(r, k) for r in rows) for k in (LOC, MECH)]
        print("Eligible closed queries (L1 / L2 / L3):", " / ".join(map(str, sizes)))


def show_pair(train):
    """Show a synthetic triplet and the same-label candidates in one batch."""
    rng = random.Random(42)
    ix = index_records(train)
    batch = train[:32]
    positive, negative = zip(*(sample_pair(q, train, ix, rng) for q in batch))
    clashes = collision_columns(batch, list(positive), list(negative))
    position = next((i for i, rows in enumerate(clashes) if rows), 0)
    print("Synthetic example:")
    for kind, row in [
        ("anchor", batch[position]),
        ("positive", positive[position]),
        ("explicit negative", negative[position]),
    ]:
        print(f"  {kind:<18} {row['defect_id']}  {row['equipment_specialty']}  {row[LABEL]}")
    print("  Same-label negative columns for this anchor (zero based):", clashes[position])


def write_partitions(sets, output):
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in sets.items():
        (output / (name + ".json")).write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf-8"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--nhtsa", type=Path, help="Directory of mapped NHTSA v2 train, val and test splits"
    )
    ap.add_argument("--snapshot", type=Path, help="Authorized historical JSON file")
    ap.add_argument(
        "--manifest",
        type=Path,
        help="Matching private split positions for the final study snapshot",
    )
    ap.add_argument("--later", type=Path, help="Optional later work-order export as JSON")
    ap.add_argument("--output", type=Path, help="Write each split to a new directory")
    args = ap.parse_args()
    if args.nhtsa is not None:
        if args.snapshot or args.later or args.manifest:
            ap.error("--nhtsa cannot be combined with work-order inputs.")
        sets = read_nhtsa_splits(args.nhtsa)
        describe(sets)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
            for name, rows in sets.items():
                (args.output / f"{name}_dataset.json").write_text(
                    json.dumps({"RECORDS": rows}, ensure_ascii=False), encoding="utf-8"
                )
        return
    if args.snapshot is None:
        if args.manifest or args.later:
            ap.error("--manifest and --later are only valid with --snapshot.")
        sets = synthetic_split()
        print("Synthetic work orders only.")
        describe(sets)
        show_pair(sets["train"])
    else:
        if not args.manifest or not args.output:
            ap.error("--snapshot requires a matching --manifest and a new --output directory.")
        clean = list(clean_primary(read_json(args.snapshot)))
        sets = split_snapshot(clean, args.manifest)
        if args.later:
            sets["A"], sets["B"] = later_sets(read_json(args.later), clean)
        describe(sets)
    if args.output:
        if args.output.exists():
            ap.error("Choose a new output directory. Existing files will not be overwritten.")
        write_partitions(sets, args.output)


if __name__ == "__main__":
    main()
