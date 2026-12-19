"""Prepare balanced, held-out Krio/Mende/Temne SFT data from approved local sources."""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


SOURCE_NAME = "Summit local manuals"
LANGUAGES = ("krio", "mende", "temne")
LANGUAGE_NAMES = {language: language.title() for language in LANGUAGES}
TRAIN_VARIANTS = {"krio": 5, "mende": 1, "temne": 11}
EN_TO_LOCAL = (
    "Translate from English to {language}:\n{text}",
    "Translate the following English text into natural {language}:\n{text}",
    "How would a fluent {language} speaker say this?\n{text}",
    "Write the {language} equivalent of this English text:\n{text}",
    "Render this English text naturally in {language}:\n{text}",
    "Give a faithful {language} translation of this text:\n{text}",
    "Express this English meaning in {language}:\n{text}",
    "Convert this English text to {language} without changing its meaning:\n{text}",
    "Say this in {language}, preserving the original meaning:\n{text}",
    "Produce a natural {language} version of this English text:\n{text}",
    "Translate this into clear and natural {language}:\n{text}",
)
LOCAL_TO_EN = (
    "Translate from {language} to English:\n{text}",
    "Translate the following {language} text into English:\n{text}",
    "What does this {language} text mean in English?\n{text}",
    "Interpret this {language} text in English:\n{text}",
    "Give the English meaning of this {language} text:\n{text}",
    "Render this {language} text in clear English:\n{text}",
    "Explain this {language} text in English:\n{text}",
    "Convert this {language} text into English while preserving its meaning:\n{text}",
    "Translate this {language} message into English:\n{text}",
    "Write a faithful English translation of this {language} text:\n{text}",
    "Express this {language} message in English:\n{text}",
)
TRANSLATION_PROMPT = re.compile(
    r"^Translate from (English|Krio|Mende|Temne) to (English|Krio|Mende|Temne):\s*(.*)$",
    re.DOTALL,
)


def _read_local_rows(path):
    rows = []
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip() or SOURCE_NAME not in line:
                continue
            row = json.loads(line)
            if row.get("source") != SOURCE_NAME:
                continue
            messages = row.get("messages")
            if (not isinstance(messages, list) or len(messages) != 2
                    or messages[0].get("role") != "user"
                    or messages[1].get("role") != "assistant"):
                raise ValueError(f"invalid local translation messages at {path}:{line_number}")
            match = TRANSLATION_PROMPT.fullmatch(messages[0].get("content", ""))
            if not match:
                raise ValueError(f"invalid local translation prompt at {path}:{line_number}")
            source_language, target_language, text = match.groups()
            if source_language == "English" and target_language.lower() in LANGUAGE_NAMES:
                language, direction = target_language.lower(), "en_to_local"
            elif target_language == "English" and source_language.lower() in LANGUAGE_NAMES:
                language, direction = source_language.lower(), "local_to_en"
            else:
                raise ValueError(f"unsupported language direction at {path}:{line_number}")
            if not text.strip() or not messages[1].get("content", "").strip():
                raise ValueError(f"empty local translation text at {path}:{line_number}")
            group_id = row.get("group_id")
            if not isinstance(group_id, str) or not group_id:
                raise ValueError(f"missing local translation group id at {path}:{line_number}")
            rows.append({
                "group_id": group_id,
                "language": language,
                "direction": direction,
                "text": text,
                "target": messages[1]["content"].strip(),
                "source": SOURCE_NAME,
            })
    return rows


def _variant_prompt(row, variant):
    language = LANGUAGE_NAMES[row["language"]]
    templates = EN_TO_LOCAL if row["direction"] == "en_to_local" else LOCAL_TO_EN
    return templates[variant].format(language=language, text=row["text"].strip())


def _as_sft_row(row, variant=0):
    return {
        "group_id": row["group_id"],
        "source": SOURCE_NAME,
        "language": "en" if row["direction"] == "en_to_local" else row["language"],
        "local_language": row["language"],
        "messages": [
            {"role": "user", "content": _variant_prompt(row, variant)},
            {"role": "assistant", "content": row["target"]},
        ],
    }


def _stable_group_key(group_id):
    return hashlib.sha256(group_id.encode("utf-8")).hexdigest()


def prepare_dataset(source_data):
    source_data = Path(source_data)
    manifest_path = source_data / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("source data manifest missing; prepare data_qwen first")
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if SOURCE_NAME not in source_manifest.get("sources", {}):
        raise ValueError("upstream manifest does not authorize Summit local manuals")

    train_groups = {language: defaultdict(list) for language in LANGUAGES}
    seen = set()
    for row in _read_local_rows(source_data / "train.jsonl"):
        key = (row["group_id"], row["direction"], row["text"].casefold(), row["target"].casefold())
        if key not in seen:
            seen.add(key)
            train_groups[row["language"]][row["group_id"]].append(row)

    test_rows = _read_local_rows(source_data / "test.jsonl")
    test_groups = {row["group_id"] for row in test_rows}
    train_group_ids = {group_id for groups in train_groups.values() for group_id in groups}
    if train_group_ids & test_groups:
        raise ValueError("local language group leakage between upstream train and test splits")
    if not test_rows:
        raise ValueError("no held-out local-language test rows found")

    splits = {name: [] for name in ("train", "validation", "test")}
    validation_group_count = min(17, min(len(train_groups[language]) for language in LANGUAGES))
    if validation_group_count < 1:
        raise ValueError("each language needs at least one train group for validation")

    selected_validation = {}
    for language in LANGUAGES:
        ordered = sorted(train_groups[language], key=_stable_group_key)
        selected_validation[language] = set(ordered[:validation_group_count])
        for group_id in ordered:
            target_split = "validation" if group_id in selected_validation[language] else "train"
            variants = 1 if target_split == "validation" else TRAIN_VARIANTS[language]
            for row in train_groups[language][group_id]:
                for variant in range(variants):
                    splits[target_split].append(_as_sft_row(row, variant))

    for row in test_rows:
        splits["test"].append(_as_sft_row(row))

    splits["validation"].sort(key=lambda row: hashlib.sha256(
        (row["group_id"] + "\0" + row["messages"][0]["content"]).encode("utf-8")
    ).hexdigest())

    split_groups = {
        split: {row["group_id"] for row in rows}
        for split, rows in splits.items()
    }
    if (split_groups["train"] & split_groups["validation"]
            or split_groups["train"] & split_groups["test"]
            or split_groups["validation"] & split_groups["test"]):
        raise ValueError("group leakage detected after local-language split")
    if any(not splits[name] for name in splits):
        raise ValueError("all train, validation, and test splits must be non-empty")

    counts = {
        split: {
            language: sum(row["local_language"] == language for row in rows)
            for language in LANGUAGES
        }
        for split, rows in splits.items()
    }
    group_counts = {
        split: {
            language: len({row["group_id"] for row in rows if row["local_language"] == language})
            for language in LANGUAGES
        }
        for split, rows in splits.items()
    }
    stats = {
        "row_counts": counts,
        "group_counts": group_counts,
        "train_prompt_variants": TRAIN_VARIANTS,
        "upstream_test_group_count": len(test_groups),
    }
    return splits, stats, source_manifest


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", default="data_qwen")
    parser.add_argument("--out", default="data_qwen_local_languages")
    args = parser.parse_args(argv)
    source_data = Path(args.source_data).resolve()
    output = Path(args.out).resolve()
    if output.exists():
        parser.error(f"refusing to overwrite existing output directory: {output}")

    splits, stats, source_manifest = prepare_dataset(source_data)
    output.mkdir(parents=True)
    for split, rows in splits.items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as target:
            for row in rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")

    source_info = source_manifest["sources"][SOURCE_NAME]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {SOURCE_NAME: source_info},
        "upstream_manifest_sha256": _sha256_file(source_data / "manifest.json"),
        "preprocessing": [
            "kept only the upstream rights-screened Summit local manuals source",
            "made a validation split by bilingual group before prompt augmentation",
            "kept the upstream held-out test groups untouched",
            "balanced language exposure with instruction variants; no source text was duplicated across splits",
        ],
        **stats,
        "rights_note": "This data excludes attached JW publication pairs and other sources marked rights-unconfirmed in data/SOURCES.md.",
        "evaluation_note": "Small OCR-derived corpora need native-speaker review; held-out metrics are not a substitute for that review.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()