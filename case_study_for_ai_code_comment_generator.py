"""Preprocessing code of the case study, cleaned up from the Colab notebook.

The Tiny Transformer and its training are in tiny_transformer.py.
The code that measures BLEU, ROUGE and latency is in evaluate_models.py.
"""

from datasets import Dataset
from transformers import AutoTokenizer

MODEL_NAME = "Salesforce/codet5-small"
MAX_CODE_LENGTH = 512
MAX_COMMENT_LENGTH = 128

# Three mock samples, used to evaluate CodeT5-small.
RAW_DATA = {
    "code": [
        "def multiply(a, b):\n    return a * b",
        "def find_max(data_list):\n    return max(data_list)",
        "def calculate_area(radius):\n    import math\n    return math.pi * radius ** 2",
    ],
    "comment": [
        "Multiplies two numbers and returns the result.",
        "Identifies and returns the largest element in a list.",
        "Calculates the area of a circle given its radius.",
    ],
}


def build_dataset(tokenizer, raw_data=RAW_DATA):
    """Tokenize the code (input) and the comments (labels) to fixed lengths."""

    def tokenize(examples):
        model_inputs = tokenizer(
            examples["code"], max_length=MAX_CODE_LENGTH, padding="max_length", truncation=True
        )
        labels = tokenizer(
            examples["comment"], max_length=MAX_COMMENT_LENGTH, padding="max_length", truncation=True
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    dataset = Dataset.from_dict(raw_data).map(tokenize, batched=True)
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return dataset


def show_preprocessing(tokenizer):
    """Print how one code sample and its comment look after tokenization."""
    code = RAW_DATA["code"][0]
    comment = RAW_DATA["comment"][0]
    code_ids = tokenizer(code)["input_ids"]
    comment_ids = tokenizer(comment)["input_ids"]
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Code tokens:     {tokenizer.convert_ids_to_tokens(code_ids)}")
    print(f"Code ids:        {code_ids}")
    print(f"Comment:         {tokenizer.decode(comment_ids, skip_special_tokens=True)}")
    print(f"Comment ids:     {comment_ids}")


if __name__ == "__main__":
    codet5_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    show_preprocessing(codet5_tokenizer)
    print(build_dataset(codet5_tokenizer))
