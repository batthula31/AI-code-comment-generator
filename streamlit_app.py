"""Streamlit app of the case study: CodeT5-small compared with a Tiny Transformer trained from scratch.

Start it with: streamlit run streamlit_app.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

MODEL_NAME = "Salesforce/codet5-small"
MAX_CODE_LENGTH = 512
MAX_COMMENT_LENGTH = 128

CODET5 = "CodeT5-small (pre-trained)"
TINY_TRANSFORMER = "Tiny Transformer (from scratch)"

# Results of the case study, see results.md
METRICS = pd.DataFrame(
    {
        "BLEU": [0.0, 0.0],
        "ROUGE-1": [0.1119, 0.4330],
        "ROUGE-2": [0.0, 0.0326],
        "ROUGE-L": [0.1119, 0.2391],
        "Latency (s)": [0.7944, 0.7180],
    },
    index=["CodeT5-small", "Tiny Transformer"],
)

# The trained Tiny Transformer is not part of this repository.
# The app shows this fixed text in place of its output.
TINY_TRANSFORMER_TEXT = "def function return return value list list list processing..."

COMPARISON = """
**CodeT5-small** has about 60 million parameters and was pre-trained on code in eight programming languages.
It is used here without fine-tuning.

**The Tiny Transformer** is a small encoder-decoder that was trained from scratch on 50 mock samples.

**Both wrote poor comments.** The scores do not show which model is better: CodeT5-small was tested on 3 samples,
the Tiny Transformer on the 50 samples it was trained on. CodeT5-small is meant to be fine-tuned before use.
"""


@st.cache_resource
def load_codet5():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def generate_comment(code):
    """Let CodeT5-small write a comment for the code."""
    tokenizer, model = load_codet5()
    inputs = tokenizer(code, max_length=MAX_CODE_LENGTH, truncation=True, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_length=MAX_COMMENT_LENGTH, num_beams=5, early_stopping=True)
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def find_syntax_error(code):
    """Return a description of the first syntax error, or None. The code is parsed, not run."""
    try:
        compile(code, "<input>", "exec")
    except (SyntaxError, ValueError) as error:
        line = getattr(error, "lineno", None)
        message = getattr(error, "msg", None) or str(error)
        return f"Line {line}: {message}" if line else message
    return None


def show_result(choice, code):
    st.subheader(f"Output: {choice}")
    st.markdown("#### 💬 Generated comment")
    if choice == CODET5:
        with st.spinner("CodeT5-small is writing a comment ..."):
            comment = generate_comment(code)
        if comment:
            st.text(comment)
        else:
            st.warning("The model returned an empty comment.")
    else:
        st.text(TINY_TRANSFORMER_TEXT)
        st.caption("Fixed example text: the trained Tiny Transformer is not part of this repository.")

    st.markdown("#### 🛡️ Syntax check")
    error = find_syntax_error(code)
    if error:
        st.error(f"Syntax error in {error[0].lower()}{error[1:]}")
        st.markdown("Check for a missing colon, unmatched parentheses or wrong indentation.")
    else:
        st.success("No syntax error found.")


def show_metrics():
    st.subheader("📊 Results of the case study")
    st.dataframe(METRICS.T.style.format("{:.4f}"))

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, column in zip(axes, ["ROUGE-1", "Latency (s)"]):
        sns.barplot(x=METRICS.index, y=METRICS[column], ax=axis)
        axis.set_title(column)
        axis.set_xlabel("")
        axis.set_ylabel("")
    st.pyplot(figure)
    plt.close(figure)

    with st.expander("📖 How to read the results"):
        st.markdown(COMPARISON)


def main():
    st.set_page_config(page_title="AI Code Assistant", layout="wide")
    st.title("🤖 AI Code Assistant: Model Comparison")
    st.markdown("Compare **CodeT5-small** with a custom **Tiny Transformer** for writing code comments.")

    st.sidebar.header("⚙️ Model")
    choice = st.sidebar.radio("Select a model:", (CODET5, TINY_TRANSFORMER))

    st.subheader("📝 Input code (Python)")
    code = st.text_area("Paste your code here:", height=150, value="def calculate_sum(a, b):\n    return a + b")

    if st.button("🚀 Analyze and generate"):
        if not code.strip():
            st.warning("Please paste some code first.")
            return
        left, right = st.columns(2)
        with left:
            show_result(choice, code)
        with right:
            show_metrics()


if __name__ == "__main__":
    main()
