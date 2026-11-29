import json
import pandas as pd
from pathlib import Path

# Project directories
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "processed"

TRAIN_FILE = DATA_DIR / "train_raw.jsonl"
EXCEL_FILE = DATA_DIR / "data_starter.xlsx"
TEST_FILE = DATA_DIR / "test_raw.jsonl"

OUTPUT_FILE = OUTPUT_DIR / "train_combined.jsonl"

# Allowed labels
ALLOWED_CATEGORIES = {
    "delivery",
    "refund_return",
    "product_fault",
    "payment_billing",
    "account_access",
    "general_enquiry"
}

ALLOWED_URGENCY = {"low", "medium", "high"}

REQUIRED_COLUMNS = [
    "id",
    "message",
    "category",
    "urgency",
    "needs_human"
]


# 1. Load JSONL
def load_jsonl(file_path):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    return pd.DataFrame(records)


# 2. Load original training data
train_df = load_jsonl(TRAIN_FILE)

# 3. Load Excel training data
excel_df = pd.read_excel(
    EXCEL_FILE,
    sheet_name="data_starter"
)

# 4. Validate structure
def validate_structure(df, name):
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{name}: Missing columns {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    if df.isna().any().any():
        raise ValueError(f"{name}: Missing values found")

    return df


train_df = validate_structure(train_df, "Training JSONL")
excel_df = validate_structure(excel_df, "Excel")


# 5. Validate labels
def validate_labels(df, name):

    invalid_categories = set(df["category"]) - ALLOWED_CATEGORIES
    invalid_urgency = set(df["urgency"]) - ALLOWED_URGENCY

    if invalid_categories:
        raise ValueError(
            f"{name}: Invalid categories {invalid_categories}"
        )

    if invalid_urgency:
        raise ValueError(
            f"{name}: Invalid urgency {invalid_urgency}"
        )

    if not df["needs_human"].map(
        lambda x: isinstance(x, bool)
    ).all():
        raise ValueError(
            f"{name}: needs_human must be Boolean"
        )

    # High urgency must require a human
    if not (
        df.loc[df["urgency"] == "high", "needs_human"]
        .all()
    ):
        raise ValueError(
            f"{name}: High urgency must have needs_human=True"
        )

    # Low urgency must not require a human
    if (
        df.loc[df["urgency"] == "low", "needs_human"]
        .any()
    ):
        raise ValueError(
            f"{name}: Low urgency must have needs_human=False"
        )


validate_labels(train_df, "Training JSONL")
validate_labels(excel_df, "Excel")


# 6. Check duplicate IDs and messages
def normalized_messages(df):
    return (
        df["message"]
        .str.strip()
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
    )


for name, df in [
    ("Training", train_df),
    ("Excel", excel_df)
]:
    if df["id"].duplicated().any():
        raise ValueError(f"{name}: Duplicate IDs found")

    if normalized_messages(df).duplicated().any():
        raise ValueError(f"{name}: Duplicate messages found")


# 7. Combine training sources
combined_df = pd.concat(
    [train_df, excel_df],
    ignore_index=True
)

if combined_df["id"].duplicated().any():
    raise ValueError("Duplicate IDs across datasets")

if normalized_messages(combined_df).duplicated().any():
    raise ValueError("Duplicate messages across datasets")


# 8. Check overlap with test messages
test_df = load_jsonl(TEST_FILE)

test_messages = set(
    normalized_messages(test_df).tolist()
)

train_messages = set(
    normalized_messages(combined_df).tolist()
)

overlap = train_messages.intersection(test_messages)

if overlap:
    raise ValueError(
        f"Training/test message overlap detected: {len(overlap)}"
    )


# 9. Save combined dataset
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    for record in combined_df.to_dict(orient="records"):

        file.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )


# 10. Print summary
print("Dataset preparation successful!")
print("--------------------------------")
print("Original training:", len(train_df))
print("Excel training:", len(excel_df))
print("Combined training:", len(combined_df))
print("Test records used for training: 0")
print("Test overlap:", len(overlap))
print("Output:", OUTPUT_FILE)