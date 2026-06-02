import json

from router import classify_query

EVAL_PATH = "data/retrieval_eval.jsonl"

counts = {
    "factoid": 0,
    "semantic": 0,
    "mixed": 0,
}

correct = 0
total = 0

with open(EVAL_PATH, "r", encoding="utf-8") as f:

    for line in f:

        row = json.loads(line)

        query = row["query"]
        true_type = row["query_type"]

        prediction = classify_query(query)

        counts[prediction] += 1
        total += 1

        # paraphrastic in dataset = semantic in router
        expected = "semantic" if true_type == "paraphrastic" else true_type

        if prediction == expected:
            correct += 1
            status = "✓"
        else:
            status = "✗"

        print(
            f"{status}  "
            f"TRUE={true_type:12} "
            f"PRED={prediction:8} "
            f"QUERY={query}"
        )

print("\n" + "=" * 80)
print("COUNTS")
print("=" * 80)

print(counts)

print("\n" + "=" * 80)
print("CLASSIFICATION ACCURACY")
print("=" * 80)

print(f"{correct}/{total} = " f"{100 * correct / total:.2f}%")
