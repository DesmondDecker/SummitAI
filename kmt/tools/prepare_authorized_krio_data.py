"""Prepare user-authorized Krio JSONL pairs with group-safe splits."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


BASE_SOURCE = "Summit local manuals"
AUTHORIZED_SOURCE = "user-authorized Krio material"
LANGUAGE_GROUP_PREFIX = "krio-en:"
SPLIT_PRIORITY = {"train": 0, "validation": 1, "test": 2}


def _normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold()


def _group_id(english):
    digest = hashlib.sha256(_normalize(english).encode("utf-8")).hexdigest()
    return LANGUAGE_GROUP_PREFIX + digest


def _hashed_split(group_id):
    bucket = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if bucket < 90 else "validation" if bucket < 95 else "test"


def _translation_rows(english, krio, source, split_hint=None):
    return {
        "english": english.strip(),
        "krio": krio.strip(),
        "source": source,
        "split_hint": split_hint,
    }


def _read_attachment_pairs(paths):
    pairs, stats = {}, Counter()
    source_files = []
    for path in paths:
        path = Path(path).resolve()
        if not path.is_file():
            raise ValueError(f"Krio input file not found: {path}")
        source_files.append({"filename": path.name, "sha256": _sha256_file(path)})
        with path.open(encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON in {path.name} line {line_number}: {exc}") from exc
                english = row.get("eng") if isinstance(row, dict) else None
                krio = row.get("kri") if isinstance(row, dict) else None
                if not (isinstance(english, str) and isinstance(krio, str)):
                    messages = row.get("messages") if isinstance(row, dict) else None
                    if not isinstance(messages, list):
                        raise ValueError(f"expected eng/kri or messages row in {path.name}:{line_number}")
                    user = next((message for message in reversed(messages)
                                 if isinstance(message, dict) and message.get("role") == "user"), None)
                    assistant = next((message for message in reversed(messages)
                                      if isinstance(message, dict) and message.get("role") == "assistant"), None)
                    english = user.get("content") if user else None
                    krio = assistant.get("content") if assistant else None
                if not (isinstance(english, str) and english.strip()
                        and isinstance(krio, str) and krio.strip()):
                    raise ValueError(f"empty or malformed English/Krio pair in {path.name}:{line_number}")
                stats["input_rows"] += 1
                key = (_normalize(english), _normalize(krio))
                if key in pairs:
                    stats["duplicate_pairs_removed"] += 1
                    continue
                pairs[key] = _translation_rows(english, krio, AUTHORIZED_SOURCE)
    stats["unique_authorized_pairs"] = len(pairs)
    return pairs, stats, source_files


def _read_base_data(path, pairs, split_hints):
    base_pair_keys = set()
    for split in ("train", "validation", "test"):
        with (path / f"{split}.jsonl").open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("source") != BASE_SOURCE or row.get("local_language") != "krio":
                    continue
                messages = row.get("messages", [])
                if len(messages) != 2 or messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
                    raise ValueError(f"invalid approved Krio pair in {split}.jsonl:{line_number}")
                prompt = messages[0].get("content", "")
                if "\n" not in prompt:
                    raise ValueError(f"approved Krio prompt has no text separator in {split}.jsonl:{line_number}")
                text = prompt.split("\n", 1)[1].strip()
                if row.get("language") == "en":
                    english, krio = text, messages[1]["content"].strip()
                else:
                    krio, english = text, messages[1]["content"].strip()
                pair_key = (_normalize(english), _normalize(krio))
                group_id = _group_id(english)
                split_hints[group_id].append(split)
                if pair_key in pairs:
                    pairs[pair_key]["split_hint"] = split
                    pairs[pair_key]["source"] = BASE_SOURCE
                    base_pair_keys.add(pair_key)
                elif pair_key not in base_pair_keys:
                    pairs[pair_key] = _translation_rows(english, krio, BASE_SOURCE, split)
                    base_pair_keys.add(pair_key)
    return base_pair_keys


def _as_sft_rows(pair_key, pair, group_id):
    english, krio = pair["english"], pair["krio"]
    common = {"group_id": group_id, "source": pair["source"], "local_language": "krio"}
    return [
        {
            **common,
            "language": "en",
            "messages": [
                {"role": "user", "content": f"Translate from English to Krio:\n{english}"},
                {"role": "assistant", "content": krio},
            ],
        },
        {
            **common,
            "language": "krio",
            "messages": [
                {"role": "user", "content": f"Translate from Krio to English:\n{krio}"},
                {"role": "assistant", "content": english},
            ],
        },
    ]


def prepare_dataset(approved_data, input_paths):
    approved_data = Path(approved_data).resolve()
    if not (approved_data / "manifest.json").is_file():
        raise ValueError("approved local-language data manifest missing")
    approved_manifest = json.loads((approved_data / "manifest.json").read_text(encoding="utf-8"))
    pairs, stats, source_files = _read_attachment_pairs(input_paths)
    stats = dict(stats)
    split_hints = defaultdict(list)
    base_pair_keys = _read_base_data(approved_data, pairs, split_hints)

    splits = {name: [] for name in ("train", "validation", "test")}
    split_groups = {name: set() for name in splits}
    for pair_key, pair in pairs.items():
        english, _ = pair_key
        group_id = _group_id(english)
        hints = split_hints.get(group_id, [])
        split = max(hints, key=lambda value: SPLIT_PRIORITY[value]) if hints else _hashed_split(group_id)
        split_groups[split].add(group_id)
        splits[split].extend(_as_sft_rows(pair_key, pair, group_id))

    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if split_groups[left] & split_groups[right]:
            raise ValueError(f"group leakage between {left} and {right}")
    if any(not splits[name] for name in splits):
        raise ValueError("all train, validation, and test splits must be non-empty")

    stats.update({
        "base_approved_krio_pairs": len(base_pair_keys),
        "split_rows": {split: len(rows) for split, rows in splits.items()},
        "split_groups": {split: len(groups) for split, groups in split_groups.items()},
    })
    return splits, stats, source_files, approved_manifest


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-data", default="data_qwen_local_languages_final")
    parser.add_argument("--out", default="data_qwen_authorized_krio_final")
    parser.add_argument("--input", action="append", required=True,
                        help="authorized UTF-8 JSONL pair file; may be supplied more than once")
    args = parser.parse_args(argv)
    output = Path(args.out).resolve()
    if output.exists():
        parser.error(f"refusing to overwrite existing output directory: {output}")

    splits, stats, source_files, approved_manifest = prepare_dataset(args.approved_data, args.input)
    output.mkdir(parents=True)
    for split, rows in splits.items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as target:
            for row in rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")

    sources = {BASE_SOURCE: approved_manifest["sources"][BASE_SOURCE]}
    sources[AUTHORIZED_SOURCE] = {
        "files": source_files,
        "license": "User confirms the applicable licenses are available and permit this training; license identifier not provided in this run.",
        "use": "English-Krio translation and interpretation training; local model training only.",
    }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "approved_data_manifest_sha256": _sha256_file(Path(args.approved_data).resolve() / "manifest.json"),
        "preprocessing": [
            "accepted eng/kri and user/assistant JSONL records",
            "deduplicated normalized English/Krio pairs across all input files",
            "grouped every translation direction by normalized English source before deterministic 90/5/5 splitting",
            "kept existing approved validation/test groups in their original split",
            "created both English-to-Krio and Krio-to-English examples",
        ],
        **stats,
        "rights_note": "Training uses the user-authorized files locally. Confirm license identifier before publishing model weights or datasets.",
        "evaluation_note": "Held-out metrics must be supplemented by native-speaker review; much of the authorized corpus is domain-specific.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()