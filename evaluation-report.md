# Module 7 Week A — Lab Evaluation Report

## Dataset

AARSynth App Reviews (Sentences-50Agree): 7,472 user reviews across 9 mobile apps,
labeled with 3 sentiment classes (0=negative, 1=neutral, 2=positive) using ≥50% annotator agreement.
The dataset was split 80/20 (train: ~5,977 / test: ~1,495) with seed=42.

## Model and hyperparameters

- Backbone: distilbert-base-uncased
- Number of labels: 3
- Learning rate: 5e-5
- Epochs: 2
- Batch size: 8
- max_length: 128
- Seed: 42 (set_seed + TrainingArguments)
- Training time: ~XX min on CPU (fill in after run)

## Metrics on the test split

Aggregate:

| Metric | Value |
|---|---|
| Accuracy | fill in from metrics.json |
| Macro-F1 | fill in from metrics.json |

Per class (read from `metrics.json`):

| Class | F1 | Precision | Recall |
|---|---|---|---|
| Negative | ... | ... | ... |
| Neutral  | ... | ... | ... |
| Positive | ... | ... | ... |

## Confusion matrix

(fill in from confusion_matrix.csv after training)

| | negative | neutral | positive |
|---|---|---|---|
| **negative** | ... | ... | ... |
| **neutral**  | ... | ... | ... |
| **positive** | ... | ... | ... |

## Three qualitative error examples (one per class)

(fill in from predictions.csv — pick one misclassification per gold label)

### Example 1 — Gold: negative, Predicted: ...

- **Text**: "..."
- **Gold label**: negative
- **Predicted label**: ...
- **Predicted probability for gold label**: (read `prob_negative` column)
- **Why**: ...

### Example 2 — Gold: neutral, Predicted: ...

- **Text**: "..."
- **Gold label**: neutral
- **Predicted label**: ...
- **Predicted probability for gold label**: (read `prob_neutral` column)
- **Why**: ...

### Example 3 — Gold: positive, Predicted: ...

- **Text**: "..."
- **Gold label**: positive
- **Predicted label**: ...
- **Predicted probability for gold label**: (read `prob_positive` column)
- **Why**: ...

## Hugging Face Hub model URL

https://huggingface.co/yousramansour/m7-app-review-sentiment
