# nlp-finetune-amd

Fine-tuning BERT and GPT-2 on custom datasets using AMD GPUs with ROCm.

## What's here

- `train_bert.py` - Fine-tune BERT for text classification
- `train_gpt2.py` - Fine-tune GPT-2 for text generation (causal LM)
- `data_utils.py` - Data loading and preprocessing utilities
- `configs/` - Training configs (yaml)

## Requirements

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.0
pip install transformers datasets accelerate pyyaml
```

## Fine-tuning BERT

```bash
python train_bert.py \
  --model bert-base-uncased \
  --dataset imdb \
  --epochs 3 \
  --batch-size 16 \
  --lr 2e-5
```

## Fine-tuning GPT-2

```bash
python train_gpt2.py \
  --model gpt2 \
  --dataset wikitext \
  --epochs 5 \
  --batch-size 8 \
  --lr 5e-5
```

## Custom datasets

Put your data in `data/` as CSV or JSON. See `data_utils.py` for format.

CSV format:
```csv
text,label
"This movie was great",positive
"Terrible film",negative
```

JSON format:
```json
[{"text": "example", "label": "positive"}]
```

## Notes

- Tested on MI210 with ROCm 6.0
- mixed precision (fp16) works fine on AMD GPUs via PyTorch AMP
- Gradient accumulation for larger effective batch sizes when VRAM limited
