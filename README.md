# AI Code Comment Generator

Can a Transformer write comments that explain Python code to beginners? This case study compares two models:

- **CodeT5-small**, a pre-trained model, used without fine-tuning
- **Tiny Transformer**, a small encoder-decoder that I trained from scratch in PyTorch on 50 mock samples

I made it for the course Machine Learning and Deep Learning at Technische Hochschule Deggendorf.

![Start page of the web app](app.png)

## Results of the case study

| Metric | CodeT5-small | Tiny Transformer |
|---|---|---|
| BLEU | 0.0000 | 0.0000 |
| ROUGE-1 F1 | 0.1119 | 0.4330 |
| ROUGE-2 F1 | 0.0000 | 0.0326 |
| ROUGE-L F1 | 0.1119 | 0.2391 |
| Average latency | 0.7944 s | 0.7180 s |

Both models wrote poor comments. The scores do not show which model is better, because the models were tested on different samples: CodeT5-small on 3 samples, the Tiny Transformer on the 50 samples it was trained on.

## Check of the results

The training code in the notebook had a mistake: it compared the predictions with the labels in the wrong order. This version corrects it. The Tiny Transformer was trained again, and both models were also tested on the same 3 samples of new code.

| Metric | CodeT5-small, new code | Tiny Transformer, new code | Tiny Transformer, own training samples |
|---|---|---|---|
| BLEU | 0.0000 | 0.0000 | 0.7243 |
| ROUGE-1 F1 | 0.1119 | 0.1668 | 0.8521 |
| ROUGE-2 F1 | 0.0000 | 0.0000 | 0.7873 |
| ROUGE-L F1 | 0.1119 | 0.1200 | 0.8236 |

- The Tiny Transformer now repeats its training comments almost word for word. The 50 samples follow one template and differ only in a number.
- On new code it still writes the training comment, so it has memorized the samples and does not understand the code.

`python evaluate_models.py` repeats this check. The scores of the Tiny Transformer change a little from run to run, because it picks words at random.

What I take from it: 50 samples are far too few to train a model, CodeT5-small [is meant to be fine-tuned first](https://huggingface.co/Salesforce/codet5-small), and a better score is not always a better comment.

More detail is in [problem_statement.md](problem_statement.md), [solution_design.md](solution_design.md) and [results.md](results.md).

## Web app

Paste Python code and choose a model. The app shows the generated comment, a syntax check and the results above. For the Tiny Transformer it shows a fixed example text, because the trained model is not part of this repository.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first comment takes longer, because CodeT5-small is downloaded from Hugging Face.

## Files

| File | Content |
|---|---|
| `streamlit_app.py` | The web app |
| `case_study_for_ai_code_comment_generator.py` | Preprocessing code from the notebook |
| `tiny_transformer.py` | The Tiny Transformer: model, training samples and training |
| `evaluate_models.py` | Measures BLEU, ROUGE and latency of both models |
| `examples/` | Example input and an example output |
| `output casre.pdf`, `Screenshot 2025-12-24 204803.png` | The first version of the app |

## Next steps

- Train and test on real code instead of mock samples
- Fine-tune CodeT5-small on a large set of real code and comments
- Evaluate with BERTScore and with human ratings

## Author

Srikar Batthula

## License

[MIT License](LICENSE)
