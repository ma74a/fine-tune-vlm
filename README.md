# SmolVLM Chart Question Answering (LoRA fine-tune)

Fine-tuning [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) with **LoRA / QLoRA** to answer questions about charts, trained on [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA). Training runs on a free Colab **T4 GPU**, and inference runs locally with the saved adapter.

Given a chart image and a question, the model returns a short answer:

```
Image:    bar chart of yearly revenue
Question: Which year had the highest revenue?
Answer:   2021
```

## Project structure

```
fine-tune-vlm/
├── fine_tuning_smolvlm_chartqa.ipynb   # Colab notebook: training + evaluation
├── smolvlm-chartqa-lora/               # Trained LoRA adapter (from Colab)
│   ├── checkpoint-200/
│   └── checkpoint-214/                 # final step of the 2-epoch run
└── README.md
```

## Approach

| | |
|---|---|
| **Base model** | `HuggingFaceTB/SmolVLM-500M-Instruct` (SigLIP vision encoder + SmolLM2 language model) |
| **Dataset** | ChartQA slices: `train[:3%]` (~849), `val[:1%]`, `test[:1%]` |
| **Method** | LoRA (r=8, alpha=16, dropout=0.1) on attention and MLP projections, base model in 4-bit NF4 (QLoRA) |
| **Trainer** | TRL `SFTTrainer` with a custom data collator |
| **Precision** | fp16 on T4 (bf16 is selected automatically on Ampere and newer GPUs) |
| **Training** | 2 epochs, batch size 4 × grad accumulation 2 (effective 8), LR 1e-4, cosine schedule |
| **Images** | `do_image_splitting=False`, so one 512×512 view per image (64 visual tokens) |

Notes on the implementation:

- Each sample is formatted as a three-turn chat (system / user / assistant). The user turn holds an `{"type": "image"}` placeholder, and the PIL image is passed to the processor separately.
- The collator masks padding and image tokens in the labels (`-100`) so loss is computed only on language tokens.
- `SFTTrainer` is given the raw Hugging Face dataset, with `skip_prepare_dataset=True` and `remove_unused_columns=False`, and the **full processor** as `processing_class`. These settings are required for VLMs.

## Setup

```bash
pip install -U torch transformers peft accelerate pillow
```

A GPU is recommended. The model also runs on CPU, just slowly.

## Training (Colab)

1. Open `fine_tuning_smolvlm_chartqa.ipynb` in Google Colab.
2. Set the runtime to **T4 GPU** (`Runtime → Change runtime type`).
3. Run all cells. The notebook installs dependencies, loads ChartQA, evaluates the base model, trains the LoRA adapter, saves it to `./output`, and re-evaluates.
4. Download the adapter folder and place it in this project as `smolvlm-chartqa-lora/`.

All hyperparameters are in the notebook's configuration cell.

## Inference (local)

```python
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
ADAPTER_DIR = "smolvlm-chartqa-lora/checkpoint-214"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

processor = AutoProcessor.from_pretrained(MODEL_ID, do_image_splitting=False)
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
model = PeftModel.from_pretrained(model, ADAPTER_DIR).eval()

SYSTEM = (
    "You are a chart analysis assistant.\n"
    "Your task is to answer questions about charts by carefully\n"
    "interpreting the visual information, including labels,\n"
    "values, trends, and relationships.\n"
    "Provide accurate and concise answers based on the chart.\n"
)

def ask(image_path, question, max_new_tokens=64):
    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[[image]], return_tensors="pt").to(device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

print(ask("chart.png", "Which year had the highest revenue?"))
```

Use the **same system prompt** as in training. The adapter was trained with it, and changing it can hurt answer quality.

## Limitations and next steps

- Trained on only ~3% of ChartQA, so more data should help noticeably.
- At 512×512 per image, small chart text can be misread. Try `do_image_splitting=True` if memory allows.
- The loss covers the whole sequence. Masking everything except the assistant's answer is a natural improvement.
- Possible extensions: a larger base model (`SmolVLM-Instruct` 2.2B), merging the adapter into the base model for deployment, and a small Gradio demo.

## Acknowledgements

- [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) by Hugging Face
- [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)
- [PEFT](https://github.com/huggingface/peft), [TRL](https://github.com/huggingface/trl), and [Transformers](https://github.com/huggingface/transformers)