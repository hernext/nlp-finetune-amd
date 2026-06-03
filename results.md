# Training Results

## BERT on IMDB

| Epochs | LR | Batch | Val Acc | Val Loss | Notes |
|--------|------|-------|---------|----------|-------|
| 3 | 2e-5 | 16 | 92.1% | 0.21 | baseline |
| 3 | 3e-5 | 16 | 91.8% | 0.23 | slightly worse |
| 5 | 2e-5 | 16 | 92.4% | 0.20 | marginal gain, 5 epochs |

Best config: 3 epochs, lr=2e-5, batch=16, fp16

## GPT-2 on WikiText-103

| Epochs | LR | Batch | Val PPL | Notes |
|--------|------|-------|---------|-------|
| 3 | 5e-5 | 8 | 32.1 | not converged |
| 5 | 5e-5 | 8 | 28.7 | good |
| 5 | 5e-5 | 8+gradacc4 | 27.2 | best, effective batch 32 |

## Hardware notes

All runs on MI210 with ROCm 6.0.
- BERT: ~45 min for 3 epochs on full IMDB
- GPT-2: ~2 hours for 5 epochs on WikiText-103 (subset)
