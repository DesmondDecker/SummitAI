"""Prepare the synthetic 1M Krio corpus as guarded, balanced SFT augmentation."""
import argparse
import hashlib
import json
import os
from collections import defaultdict


TASK_GROUPS = {"train": set(), "validation": set(), "test": set()}


def topic_split(topic):
    value = int(hashlib.sha256(topic.encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 10:
        return "test"
    if value < 20:
        return "validation"
    return "train"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="data_qwen_synthetic_krio")
    parser.add_argument("--per-task-topic", type=int, default=250)
    parser.add_argument("--human-review-holdout", type=int, default=1000)
    args = parser.parse_args()

    split_rows = {name: [] for name in ("train", "validation", "test")}
    seen = set()
    selected = defaultdict(int)
    topic_counts = defaultdict(lambda: defaultdict(int))
    counts = defaultdict(int)
    bad = 0

    with open(args.input, "r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            instruction = str(row.get("instruction", "")).strip()
            input_text = str(row.get("input", "")).strip()
            output = str(row.get("output", "")).strip()
            task = str(row.get("task_type", "")).strip().lower()
            topic = str(row.get("topic", "")).strip().lower()
            if not instruction or not output or not task or not topic:
                bad += 1
                continue

            key = hashlib.sha256((input_text + "\0" + output).encode("utf-8")).hexdigest()
            if key in seen:
                continue
            seen.add(key)

            split = topic_split(topic)
            topic_counts[topic][task] += 1
            bucket = (topic, task)
            if split == "train" and selected[bucket] >= args.per_task_topic:
                continue

            if split == "test" and len(split_rows["test"]) >= args.human_review_holdout:
                continue

            messages = []
            prompt = instruction
            if input_text:
                prompt += "\n" + input_text
            messages.append({"role": "user", "content": prompt})
            messages.append({"role": "assistant", "content": output})

            prepared = {
                "group_id": f"synthetic-krio:{key}",
                "source": "Summit synthetic Krio starter corpus",
                "language": "krio",
                "topic": topic,
                "task_type": task,
                "messages": messages,
            }
            split_rows[split].append(prepared)
            counts[split] += 1
            if split == "train":
                selected[bucket] += 1

    os.makedirs(args.out, exist_ok=True)
    for split, rows in split_rows.items():
        path = os.path.join(args.out, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as target:
            for row in rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "source_file": os.path.abspath(args.input),
        "source_sha256": hashlib.sha256(open(args.input, "rb").read()).hexdigest(),
        "purpose": "synthetic Krio augmentation only; requires human-native review",
        "deduplicated_exact_pairs": len(seen),
        "invalid_or_missing_rows_skipped": bad,
        "topic_split": "topic hash: 80% train, 10% validation, 10% test",
        "per_task_topic_train_cap": args.per_task_topic,
        "human_review_holdout_rows": args.human_review_holdout,
        "counts": counts,
        "topic_counts_seen": {topic: dict(tasks) for topic, tasks in topic_counts.items()},
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as target:
        json.dump(manifest, target, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
