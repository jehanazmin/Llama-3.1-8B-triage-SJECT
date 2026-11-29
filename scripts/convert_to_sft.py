import json
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "processed"
DATA_DIR = ROOT / "data"

INPUT_FILE = PROCESSED_DIR / "train_final_627.jsonl"
SYSTEM_PROMPT_FILE = DATA_DIR / "system_prompt.txt"

TRAIN_OUTPUT = PROCESSED_DIR / "train_sft_627(1).jsonl"
VALIDATION_OUTPUT = PROCESSED_DIR / "validation_sft_627(1).jsonl"

RANDOM_SEED = 42
VALIDATION_RATIO = 0.10

ALLOWED_CATEGORIES = {
    "delivery",
    "refund_return",
    "product_fault",
    "payment_billing",
    "account_access",
    "general_enquiry",
}

ALLOWED_URGENCY = {"low", "medium", "high"}

# --------------------------------------------------
# 2. Load system prompt
# --------------------------------------------------

with open(SYSTEM_PROMPT_FILE, "r", encoding="utf-8") as file:
    system_prompt = file.read().strip()

if not system_prompt:
    raise ValueError("System prompt is empty.")

# --------------------------------------------------
# 3. Load combined dataset
# --------------------------------------------------

records = []

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON at line {line_number}: {error}"
            )

        records.append(record)

if not records:
    raise ValueError("No training records found.")

# --------------------------------------------------
# 4. Validate records
# --------------------------------------------------

required_fields = {
    "id", "message", "category", "urgency", "needs_human"
}

seen_ids = set()

for record in records:
    missing = required_fields - set(record.keys())

    if missing:
        raise ValueError(
            f"Record {record.get('id', 'unknown')} "
            f"is missing fields: {missing}"
        )

    if not isinstance(record["message"], str) or not record["message"].strip():
        raise ValueError(f"Invalid message in {record['id']}")

    if record["category"] not in ALLOWED_CATEGORIES:
        raise ValueError(f"Invalid category in {record['id']}")

    if record["urgency"] not in ALLOWED_URGENCY:
        raise ValueError(f"Invalid urgency in {record['id']}")

    if not isinstance(record["needs_human"], bool):
        raise ValueError(f"needs_human must be Boolean in {record['id']}")

    if record["urgency"] == "high" and not record["needs_human"]:
        raise ValueError(f"High urgency must require human review: {record['id']}")

    if record["urgency"] == "low" and record["needs_human"]:
        raise ValueError(f"Low urgency must not require human review: {record['id']}")

    if record["id"] in seen_ids:
        raise ValueError(f"Duplicate ID found: {record['id']}")

    seen_ids.add(record["id"])

# --------------------------------------------------
# 5. Group records by category
# --------------------------------------------------

category_groups = defaultdict(list)

for record in records:
    category_groups[record["category"]].append(record)

rng = random.Random(RANDOM_SEED)

train_records = []
validation_records = []

for category, group in category_groups.items():
    rng.shuffle(group)

    validation_count = max(
        1,
        round(len(group) * VALIDATION_RATIO)
    )

    validation_records.extend(group[:validation_count])
    train_records.extend(group[validation_count:])

# Shuffle the final datasets
rng.shuffle(train_records)
rng.shuffle(validation_records)

# --------------------------------------------------
# 6. Convert records into chat format
# --------------------------------------------------

def convert_to_sft(record):
    expected_output = {
        "category": record["category"],
        "urgency": record["urgency"],
        "needs_human": record["needs_human"],
    }

    assistant_response = json.dumps(
        expected_output,
        ensure_ascii=False
    )

    return {
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": record["message"],
            },
            {
                "role": "assistant",
                "content": assistant_response,
            },
        ]
    }

train_sft = [convert_to_sft(record) for record in train_records]
validation_sft = [
    convert_to_sft(record) for record in validation_records
]

# --------------------------------------------------
# 7. Save SFT datasets
# --------------------------------------------------

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def save_jsonl(records, output_file):
    with open(output_file, "w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

save_jsonl(train_sft, TRAIN_OUTPUT)
save_jsonl(validation_sft, VALIDATION_OUTPUT)

# --------------------------------------------------
# 8. Print summary
# --------------------------------------------------

print("SFT conversion successful!")
print("--------------------------------")
print("Total examples:", len(records))
print("Training examples:", len(train_sft))
print("Validation examples:", len(validation_sft))
print("Random seed:", RANDOM_SEED)
print("Validation ratio:", VALIDATION_RATIO)

print("\nTraining category distribution:")

for category in sorted(ALLOWED_CATEGORIES):
    count = sum(
        1 for record in train_records
        if record["category"] == category
    )
    print(f"{category}: {count}")

print("\nValidation category distribution:")

for category in sorted(ALLOWED_CATEGORIES):
    count = sum(
        1 for record in validation_records
        if record["category"] == category
    )
    print(f"{category}: {count}")

print("\nOutput files:")
print(TRAIN_OUTPUT)
print(VALIDATION_OUTPUT)