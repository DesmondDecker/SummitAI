"""Compare a local-language LoRA adapter with its base model on held-out pairs."""
import argparse
import gc
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kmt.evaluate import chrf
from kmt.qwen_runtime import QwenRuntime
from kmt.tokenizer import fold_text

LANGUAGES = ("krio", "mende", "temne")
SOURCE_NAME = "Summit local manuals"


def select_test_groups(path, groups_per_language, source_name=SOURCE_NAME, languages=LANGUAGES):
    groups = defaultdict(list)
    with open(path, encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source") == source_name:
                groups[row["group_id"]].append(row)

    selected = {language: [] for language in languages}
    for group_id, rows in groups.items():
        group_languages = {
            row.get("local_language") for row in rows
            if row.get("local_language") in selected
        }
        if not group_languages:
            group_languages = {row.get("language") for row in rows if row.get("language") in selected}
        if len(group_languages) != 1:
            raise ValueError(f"held-out group {group_id} must contain both translation directions")
        language = next(iter(group_languages))
        if (not any(row.get("language") == "en" for row in rows)
                or not any(row.get("language") == language for row in rows)):
            raise ValueError(f"held-out group {group_id} must contain both translation directions")
        selected[language].append((group_id, rows))

    result = {}
    for language, candidates in selected.items():
        candidates.sort(key=lambda item: hashlib.sha256(item[0].encode("utf-8")).hexdigest())
        if len(candidates) < groups_per_language:
            raise ValueError(f"not enough held-out {language} groups: {len(candidates)}")
        result[language] = [row for _, rows in candidates[:groups_per_language] for row in rows]
    return result


def score_runtime(runtime, rows_by_language, max_new_tokens=96):
    report = {}
    for language, rows in rows_by_language.items():
        exact = 0
        scores = []
        for row in rows:
            reference = row["messages"][-1]["content"].strip()
            prediction = runtime.respond([row["messages"][0]], max_new_tokens=max_new_tokens)
            exact += prediction.strip() == reference
            scores.append(chrf(fold_text(prediction).lower(), fold_text(reference).lower()))
        report[language] = {
            "examples": len(rows),
            "exact_match": exact / max(1, len(rows)),
            "chrF": sum(scores) / max(1, len(scores)),
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local Qwen base checkpoint")
    parser.add_argument("--adapter", required=True, help="candidate local-language adapter")
    parser.add_argument("--baseline-adapter", default="",
                        help="optional existing adapter for a direct candidate comparison")
    parser.add_argument("--test-data", default="data_qwen_local_languages/test.jsonl")
    parser.add_argument("--source", default=SOURCE_NAME, help="exact source label to evaluate")
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument("--groups-per-language", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if args.groups_per_language < 1 or args.max_new_tokens < 1:
        parser.error("groups-per-language and max-new-tokens must be positive")
    if not os.path.isdir(args.adapter):
        parser.error("adapter must point to a local directory")
    if args.baseline_adapter and not os.path.isdir(args.baseline_adapter):
        parser.error("baseline-adapter must point to a local directory")
    if not os.path.isfile(args.test_data):
        parser.error("held-out local-language test file not found")

    selected = select_test_groups(args.test_data, args.groups_per_language, args.source, args.languages)
    runtime = QwenRuntime(args.model, adapter_path=args.baseline_adapter or None, device=args.device)
    baseline = score_runtime(runtime, selected, args.max_new_tokens)
    del runtime
    gc.collect()

    runtime = QwenRuntime(args.model, adapter_path=args.adapter, device=args.device)
    adapted = score_runtime(runtime, selected, args.max_new_tokens)
    report = {
        "model": os.path.abspath(args.model),
        "adapter": os.path.abspath(args.adapter),
        "baseline_adapter": os.path.abspath(args.baseline_adapter) if args.baseline_adapter else None,
        "test_data": os.path.abspath(args.test_data),
        "source": args.source,
        "groups_per_language": args.groups_per_language,
        "baseline": baseline,
        "adapter_metrics": adapted,
        "note": "Small source-filtered test; scores do not establish native-speaker quality.",
    }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    print(output)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()