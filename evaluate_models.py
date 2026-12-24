"""Measure BLEU, ROUGE and latency of both models.

Both models are measured on three mock samples that they were not trained on.
The Tiny Transformer is also measured on its own 50 training samples, as in the case study.

Start it with: python evaluate_models.py
"""

import time

import sacrebleu
import torch
from rouge_score import rouge_scorer
from transformers import AutoTokenizer, T5ForConditionalGeneration

from case_study_for_ai_code_comment_generator import (
    MAX_CODE_LENGTH,
    MAX_COMMENT_LENGTH,
    MODEL_NAME,
    RAW_DATA,
)
from tiny_transformer import build_training_data, generate_comment, train_tiny_transformer


def generate_codet5_comment(model, tokenizer, code):
    """Return the comment of CodeT5-small and the seconds it took."""
    inputs = tokenizer(code, max_length=MAX_CODE_LENGTH, truncation=True, return_tensors="pt")
    start = time.time()
    with torch.no_grad():
        output = model.generate(**inputs, max_length=MAX_COMMENT_LENGTH, num_beams=5, early_stopping=True)
    return tokenizer.decode(output[0], skip_special_tokens=True), time.time() - start


def report(name, generate, data):
    """Generate a comment for every sample and print the scores."""
    results = [generate(code) for code in data["code"]]
    predictions = [comment for comment, _ in results]
    seconds = [duration for _, duration in results]
    bleu = sacrebleu.corpus_bleu(predictions, [data["comment"]], smooth_method="none").score / 100
    print(f"\n{name}, {len(predictions)} samples")
    print(f"BLEU       {bleu:.4f}")

    metrics = {"rouge1": "ROUGE-1 F1", "rouge2": "ROUGE-2 F1", "rougeL": "ROUGE-L F1"}
    scorer = rouge_scorer.RougeScorer(list(metrics))
    scores = [scorer.score(reference, text) for reference, text in zip(data["comment"], predictions)]
    for metric, label in metrics.items():
        print(f"{label} {sum(score[metric].fmeasure for score in scores) / len(scores):.4f}")
    print(f"Latency    {sum(seconds) / len(seconds):.4f} s")
    print(f"Example    {predictions[0]!r}")


def main():
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    codet5 = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).eval()
    report("CodeT5-small on new code", lambda code: generate_codet5_comment(codet5, tokenizer, code), RAW_DATA)

    tiny = train_tiny_transformer(tokenizer)

    def generate(code):
        return generate_comment(tiny, tokenizer, code)

    report("Tiny Transformer on new code", generate, RAW_DATA)
    report("Tiny Transformer on its training samples", generate, build_training_data())


if __name__ == "__main__":
    main()
