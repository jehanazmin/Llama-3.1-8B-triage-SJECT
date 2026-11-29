import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "processed"

FILES = {
    "Training": PROCESSED_DIR / "train_sft_627(1).jsonl",
    "Validation": PROCESSED_DIR / "validation_sft_627(1).jsonl",
}

EXPECTED_ROLES = ["system", "user", "assistant"]

def verify_file(name, file_path):
    count = 0

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            record = json.loads(line)
            messages = record.get("messages")

            if not isinstance(messages, list):
                raise ValueError(f"{name}, line {line_number}: messages must be a list")

            roles = [message.get("role") for message in messages]

            if roles != EXPECTED_ROLES:
                raise ValueError(f"{name}, line {line_number}: incorrect message roles")

            for message in messages:
                if not isinstance(message.get("content"), str):
                    raise ValueError(f"{name}, line {line_number}: content must be text")

            assistant_output = json.loads(messages[2]["content"])

            if set(assistant_output.keys()) != {
                "category", "urgency", "needs_human"
            }:
                raise ValueError(f"{name}, line {line_number}: incorrect output keys")

            if not isinstance(assistant_output["needs_human"], bool):
                raise ValueError(f"{name}, line {line_number}: needs_human must be Boolean")

            count += 1

    print(f"{name}: {count} examples verified")

for name, file_path in FILES.items():
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    verify_file(name, file_path)

print("--------------------------------")
print("SFT verification successful!")