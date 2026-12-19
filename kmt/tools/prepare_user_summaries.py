"""Prepare user-provided summarization examples for local Qwen SFT."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def _normalized_group_text(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def _split_for_group(group_id):
    bucket = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if bucket < 90 else "validation" if bucket < 95 else "test"


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_examples(input_path):
    """Validate, deduplicate, and split by normalized source text."""
    examples = []
    seen = set()
    duplicate_count = 0
    task_counts = Counter()
    groups = defaultdict(list)

    with open(input_path, encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
            messages = row.get("messages") if isinstance(row, dict) else None
            roles = [message.get("role") if isinstance(message, dict) else None
                     for message in messages] if isinstance(messages, list) else []
            if roles != ["system", "user", "assistant"]:
                raise ValueError(f"expected system/user/assistant messages on line {line_number}")
            system, user, assistant = (message.get("content") for message in messages)
            if any(not isinstance(value, str) or not value.strip()
                   for value in (system, user, assistant)):
                raise ValueError(f"empty or non-text message on line {line_number}")

            system, user, assistant = system.strip(), user.strip(), assistant.strip()
            normalized_user = _normalized_group_text(user)
            group_id = hashlib.sha256(normalized_user.encode("utf-8")).hexdigest()
            transformed = {
                "group_id": f"user-summary:{group_id}",
                "source": "user-provided local summarization data",
                "language": "en",
                "messages": [
                    {
                        "role": "user",
                        "content": f"{system}\n\nInput text:\n{user}",
                    },
                    {"role": "assistant", "content": assistant},
                ],
            }
            signature = json.dumps(transformed["messages"], ensure_ascii=False, sort_keys=True)
            if signature in seen:
                duplicate_count += 1
                continue
            seen.add(signature)
            groups[group_id].append(transformed)
            task_counts[system] += 1

    splits = {name: [] for name in ("train", "validation", "test")}
    for group_id, rows in groups.items():
        splits[_split_for_group(group_id)].extend(rows)
    if any(not splits[name] for name in splits):
        raise ValueError("content-group split produced an empty dataset partition")
    return splits, {
        "input_records": sum(map(len, splits.values())) + duplicate_count,
        "exact_duplicates_removed": duplicate_count,
        "unique_source_text_groups": len(groups),
        "task_counts_after_deduplication": dict(task_counts),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="local user-provided JSONL file")
    parser.add_argument("--out", required=True, help="new output directory for split JSONL files")
    args = parser.parse_args(argv)
    input_path = Path(args.input).resolve()
    output_path = Path(args.out).resolve()
    if not input_path.is_file():
        parser.error(f"input file not found: {input_path}")
    if output_path.exists():
        parser.error(f"refusing to overwrite existing output directory: {output_path}")

    splits, stats = prepare_examples(input_path)
    output_path.mkdir(parents=True)
    for name, rows in splits.items():
        with (output_path / f"{name}.jsonl").open("w", encoding="utf-8") as target:
            for row in rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "filename": input_path.name,
            "sha256": _sha256_file(input_path),
            "rights": "user-provided local data; license and redistribution rights not independently verified",
        },
        "sources": {
            "user-provided local summarization data": {
                "filename": input_path.name,
                "sha256": _sha256_file(input_path),
                "license": "user-provided; not independently verified",
                "use": "English instruction/summary pairs for local supervised fine-tuning",
            },
        },
        "preprocessing": [
            "validated each non-empty JSONL row as system/user/assistant text",
            "moved the per-example task instruction into the user prompt",
            "deduplicated exact instruction/input/answer records",
            "assigned normalized source texts to deterministic 90/5/5 splits",
        ],
        **stats,
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "split_group_counts": {
            name: sum(_split_for_group(group_id) == name for group_id in {
                row["group_id"].split(":", 1)[1] for row in rows
            })
            for name, rows in splits.items()
        },
        "validation_note": "Task-specific summarization data; held-out overlap metrics do not establish general assistant quality.",
    }
    (output_path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"split_counts": manifest["split_counts"], **stats}, indent=2))


if __name__ == "__main__":
    main()
