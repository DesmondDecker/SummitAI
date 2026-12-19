"""Mix authorized Krio translation data with everyday Krio-English manual pairs."""
import argparse
import csv
import hashlib
import json
import os
import sys


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split_index(group_id):
    value = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if value < 90 else "validation" if value < 95 else "test"


def local_manual_rows(data_dir):
    path = os.path.join(data_dir, "parallel", "krio-en.tsv")
    rows = []
    counts = {"train": 0, "validation": 0, "test": 0}
    with open(path, "r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader((line for line in source if not line.startswith("#")), delimiter="\t")
        for fields in reader:
            if len(fields) < 3:
                continue
            krio, english, provenance = fields[:3]
            quality = float(fields[3]) if len(fields) > 3 else 1.0
            if not krio.strip() or not english.strip() or quality < 0.5:
                continue
            if not provenance.startswith("peacecorps_krio"):
                continue
            digest = hashlib.sha256((krio + "\0" + english).encode("utf-8")).hexdigest()
            group_id = f"krio-manual:{digest}"
            split = split_index(group_id)
            for direction, text, target in (
                ("English", english, krio),
                ("Krio", krio, english),
            ):
                row = {
                    "group_id": group_id,
                    "source": "Summit local manuals",
                    "language": "krio" if direction == "English" else "en",
                    "messages": [
                        {"role": "user", "content": f"Translate from {direction} to {'Krio' if direction == 'English' else 'English'}:\n{text}"},
                        {"role": "assistant", "content": target},
                    ],
                }
                rows.append((split, row))
                counts[split] += 1
    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorized", default="data_qwen_authorized_krio_final")
    parser.add_argument("--local-data", default="data")
    parser.add_argument("--out", default="data_qwen_krio_balanced")
    args = parser.parse_args()

    mixed = {"train": [], "validation": [], "test": []}
    seen_groups = {}
    authorized_count = 0
    for split in ("train", "validation", "test"):
        for row in read_jsonl(os.path.join(args.authorized, f"{split}.jsonl")):
            group_id = row.get("group_id", "")
            previous = seen_groups.setdefault(group_id, split)
            if previous != split:
                raise ValueError(f"authorized group crosses splits: {group_id}")
            mixed[split].append(row)
            authorized_count += 1

    local_rows, local_counts = local_manual_rows(args.local_data)
    seen_manual_keys = set()
    for split, row in local_rows:
        key = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True)
        if key in seen_manual_keys:
            continue
        seen_manual_keys.add(key)
        mixed[split].append(row)

    os.makedirs(args.out, exist_ok=True)
    counts = {}
    for split, rows in mixed.items():
        path = os.path.join(args.out, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as target:
            for row in rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = len(rows)

    manifest = {
        "authorized_rows": authorized_count,
        "everyday_manual_rows": sum(local_counts.values()),
        "local_manual_split_rows": local_counts,
        "counts": counts,
        "sources": [
            "data_qwen_authorized_krio_final",
            "data/parallel/krio-en.tsv (peacecorps_krio only)",
        ],
        "splitting": "group IDs kept out of multiple splits",
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as target:
        json.dump(manifest, target, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
