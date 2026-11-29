# Llama-3.1-8B-triage-SJECT: Customer-Message Triage
A fine-tuned Llama 3.1 8B Instruct model that reads customer messages for a fictional Malaysian online shop and returns a structured triage record.

Fine-tuned using **Supervised Fine-Tuning (SFT) with LoRA**, using **Unsloth** on Grafilab.ai.

**Model:** [GUFF](https://huggingface.co/jehanazmin/Llama-3.1-8B-triage-SJECT-GUFF)


## Contents
- [Overview](#overview)
- [Results](#results)
- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Training](#training)
- [Evaluation](#evaluation)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [License](#license)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [Authors](#authors)


## Overview
This project addresses the task of classifying customer messages for an online shop in Malaysia. The model identifies the main issue, estimates its urgency, and determines whether human support is required.
The fine-tuning process aims to improve structured classification, urgency recognition, and consistent JSON output compared with the base instruction model.

**Input**
```text
My parcel never arrived and I was charged twice.
```

**Output**
```json
{
  "category": "delivery",
  "urgency": "medium",
  "needs_human": false
}
```

| Field | Values |
|---|---|
| `category` | delivery, refund_return, product_fault, payment_billing, account_access, general_enquiry |
| `urgency` | low, medium, high |
| `needs_human` | true, false |

The model must return only a JSON object containing exactly these three fields.


## Results
Final model score: **81%**.
Measured on 100 held-out examples that were not used in training. 
File name: `triage_test_100_questions.xlsx`
| Model | All three correct | Category | Urgency | Recall | JSON only | Hard examples |
|---|---|---|---|---|---|---|
| Fine-tuned model | 81% | 95% | 93% | 93% | 100% | 80% |

A separate evaluation using 50 held-out examples produced **49 fully correct predictions out of 50 (98%)**.
These are separate evaluation results and should not be directly compared as if they used the same scoring method.
File name: `test_raw.jsonl`
| Model | All three correct | Category | Urgency | needs_human | needs_human recall | JSON only |
|---|---|---|---|---|---|---|
| Llama 3.1 8B Instruct (base model) | 38% | 90% | 54% | 52% | 95% | 80% |
| Fine-tuned model | 98% | 100% | 98% | 100% | 100% | 100% |

**Evaluation comparison**
| Evaluation | Examples | Fully correct |
|---|---:|---:|
| Trainer benchmark | 100 | 81% overall |
| Separate held-out evaluation | 50 | 49/50 (98%) |


## Quick start
### Download the adapter
Install the Hugging Face CLI:

```bash
pip install -U huggingface_hub
```

Download the adapter:
```bash
hf download jehanazmin/Llama-3.1-8B-triage-SJECT --local-dir test_model
```


### Python with Unsloth
The following example loads the adapter and runs one customer message.
Install Unsloth in an environment with a compatible PyTorch and CUDA setup.

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="test_model",
    max_seq_length=4096,
    load_in_4bit=True
)

FastLanguageModel.for_inference(model)

system = open(
    "test_model/system_prompt.txt",
    encoding="utf-8"
).read().strip()

messages = [
    {"role": "system", "content": system},
    {"role": "user", "content": "My parcel never arrived and I was charged twice."}
]

inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
output = model.generate(input_ids=inputs, max_new_tokens=64, do_sample=False)

print(tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True))
```

Use temperature 0 for deterministic generation when using a serving interface that supports temperature settings.

**Important:** The base model must be accessible to Unsloth when loading the adapter. The adapter configuration identifies the base model.


### Requirements
| Option | Hardware | Tested version |
|---|---|---|
| Unsloth | NVIDIA GPU; training used an RTX 5090 with 32 GB VRAM | Unsloth version: dev |
| Python inference | Compatible NVIDIA GPU recommended | Python version: 3.12 and PyTorch version: |


## Dataset
The dataset contains **780 examples**.
The data was prepared for a six-category customer-message classification task.

| Split | File | Examples | Source | Languages |
|---|---|---:|---|---|
| Training | `train_combined_raw.jsonl` | 207 | Original labelled data combined, jsonl and excel | English and Malay/mixed |
| SFT training | `train_cleaned_final.jsonl` | 780 | Converted from training data and additional targeted examples | English, Malay/mixed, and other few languages |
| Test | `test_raw.jsonl` | 50 | Held-out evaluation dataset | English and Malay/mixed |

The test dataset was kept separate from the training.

**Label distribution (780-example training dataset)**

| Label | Count |
|---|---:|
| Category: account_access | 112 |
| Category: delivery | 151 |
| Category: general_enquiry | 100 |
| Category: payment_billing | 124 |
| Category: product_fault | 119 |
| Category: refund_return | 174 |
| Urgency: low | 178 |
| Urgency: medium | 440 |
| Urgency: high | 162 |
| `needs_human`: true | 346 |
| `needs_human`: false | 434 |

**Format** (one JSON object per line):

```json
{
  "id": "T001",
  "message": "How many days does standard delivery take?",
  "category": "delivery",
  "urgency": "low",
  "needs_human": false
}
```

- **Collection and labelling:** The dataset combines original labelled customer messages with additional targeted examples covering multiple issues, Malay/mixed-language messages, escalation, urgency, and indirect complaints.
- **Cleaning:** Duplicate and near-duplicate checks were performed. Incorrect labels were reviewed and corrected before preparing the SFT dataset.
- **Test separation:** The 50 held-out test examples were not included in the training or validation datasets.
- **Labelling rules:** The labelling guide defines category selection, urgency levels, escalation rules, and handling of multiple issues.
- **Data licence:** [Confirm the permission and licence for the original and additional dataset sources before publishing.]


## Training
### Method and justification
**Chosen method:** Supervised Fine-Tuning (SFT) with Low-Rank Adaptation (LoRA).
| Option considered | For | Against | Chosen? |
|---|---|---|---|
| Full fine-tuning | Updates all model parameters | Higher GPU memory and computational requirements | No |
| LoRA fine-tuning | Trains smaller adapter weights and reduces resource requirements | Depends on the base model during inference | Yes |
| QLoRA | Further reduces memory requirements through quantisation | Adds quantisation considerations to training | No |

**Why this method:**
LoRA was selected because the project uses a relatively small labelled dataset of 780 examples and requires structured classification rather than broad model retraining.

It reduces the number of trainable parameters and makes fine-tuning more practical on the available cloud GPU.

**Base model and why:**
`unsloth/Llama-3.1-8B-Instruct`

This instruction-tuned model provides an existing conversational foundation that can be adapted to follow the customer-message triage instructions and generate structured JSON responses.

**Evidence:**
The latest benchmark achieved 81% overall, with 95% category accuracy, 93% urgency accuracy, and 93% `needs_human` recall.

Further improvements are needed, particularly in overall benchmark performance and difficult examples.


### Settings
| Setting | Value |
|---|---|
| Base model | `unsloth/Llama-3.1-8B-Instruct` |
| Method | SFT with LoRA |
| Training tool | Unsloth |
| Platform | Grafilab.ai |
| GPU | NVIDIA GeForce RTX 5090 |
| GPU VRAM | 32 GB |
| Dataset | 207 examples |
| Training examples | 780 |
| Max sequence length | 1024 |
| LoRA rank | 32 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Learning rate | 0.0002 (2e-4) |
| Epochs | 3 |
| Batch size | 2 |


### Training curves
Add the exported training and validation loss graphs here when available.

```text
assets/
├── eval_loss.png
└── training_loss.png
```

**Training analysis:**
Training loss decreased during fine-tuning. Validation loss and benchmark performance were monitored to identify possible overfitting and assess generalisation.

The final training curves and exact run settings should be included to support reproducibility.

### Reproduce
Clone the repository:

```bash
git clone https://github.com/jehanazmin/Llama-3.1-8B-triage-SJECT.git
cd <repo>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the dataset:

```bash
python scripts/prepare_dataset.py
```

Convert and verify the SFT data:

```bash
python scripts/convert_to_sft.py
python scripts/verify_sft.py
```

Training was performed using the Unsloth workflow on Grafilab.ai. Follow the recorded training configuration and upload the prepared SFT training and validation datasets to the training platform.

*Update these commands if the actual script names or paths change during repository organisation.*


## Evaluation
The model was evaluated using a separate held-out test dataset containing 50 examples.

The evaluation checked:
- Category classification.
- Urgency classification.
- `needs_human` prediction and recall.
- JSON-only output compliance.
- Fully correct predictions.

**Evaluation result:** 49 out of 50 examples were fully correct (98%) in the separate held-out evaluation.

The trainer benchmark was evaluated separately and achieved 81% overall.


### Error analysis
| Message | Expected | Predicted | Why |
|---|---|---|---|
| I forgot which email I used to register. Can you look it up with my phone number? | account_access / medium / false | account_access / low / false | The model correctly identified the category as account_access and needs_human as false, but underestimated the urgency. |


## Repository structure
```text
.
├── .gitignore
├── LABELING_GUIDE.md 
├── LICENSE
├── README.md
├── requirements.txt
│
├── assets/
│   ├── comparison.png
│   ├── eval_loss.png
│   ├── graph.png
│   └── training_loss.png
│
├── config/
│   ├── parameters settings/
│   │   ├── parameters.png
│   │   ├── training memory.png
│   │   ├── training optimization.png
│   │   └── training schedule.png
│   └── training_config.yaml
│
├── data/
│    ├── data_sources.md
│    ├── data_starter.xlsx
│    ├── README.md
│    ├── LABELING_GUIDE.md   
│    ├── system_prompt.txt
│    ├── test_raw.jsonl
│    ├── train_cleaned_final.jsonl
│    ├── train_combined_raw.jsonl
│    └── train_raw.jsonl
│
├── results/
│    ├── predictions.jsonl
│    └── report.md
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── convert_to_sft.py
│   ├── verify_sft.py
│   ├── check_dataset.py
│   ├── score.py
│   ├── eval_app.py
│   ├── auto_eval.py
│   └── leaderboard.py
│
└── serving/
    ├── Modelfile
    └── serve_commands.md

```


## Limitations
- The model may struggle with ambiguous messages, multiple issues, sarcasm, and indirect complaints.
- Classification accuracy depends on the quality and consistency of the training labels.
- Malay and mixed-language messages may not always be classified correctly.
- The model can produce invalid JSON or incorrect classifications.
- The model should not make final customer-service decisions without human review, especially for safety concerns, payment disputes, account-security issues, and escalations.
- The current benchmark result indicates that further improvement is required before production use.


## License
- **Code:** MIT License.
- **Model:** Built on Llama 3.1 8B Instruct and subject to the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE), including its rules on naming shared models.
- **Data:** Dataset provided by Trainer.


## Citation
```bibtex
@misc{customer_message_triage_2026,
  author = {Jehan Azmin, Amiera Sofiya},
  title  = {Customer Message Triage: Llama 3.1 8B},
  year   = {2026},
  url    = {https://github.com/jehanazmin/Llama-3.1-8B-triage-SJECT}
}
```


## Acknowledgements
- Unsloth for the fine-tuning framework.
- Meta for the Llama 3.1 model.
- Grafilab.ai for the cloud training environment.
- The project trainer and contributors for guidance and evaluation.
 

## Authors
Jehan Azmin ([@jehanazmin](https://github.com/jehanazmin))

Amiera Sofiya ([@Amieras](https://github.com/Amieras))