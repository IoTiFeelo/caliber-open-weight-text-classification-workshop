# Example runs

Two runs of `label_csv.py` on `tweets_example.csv` with llama.cpp (20 November 2026),
using the scripts and prompt files in this folder. Compare your own results with them.

| File | What it is |
|---|---|
| `labels_14b_q8.csv` | Labels from Qwen3 14B Q8 |
| `labels_30b_a3b_q8.csv` | Labels from Qwen3 30B-A3B Q8 |
| `*.raw.jsonl` | The full server replies, including the exact prompt sent for each tweet |
| `labels_model_comparison.csv` | Both runs next to the research assistants' labels and the reference 14B labels in `tweets_example.csv` |
| `run_details.json` | The commands and settings used, plus a fingerprint of each model, script, prompt and data file, so you can check your copies are identical |

| Model | Same label as the research assistants | Same label as the reference 14B labels |
|---|---:|---:|
| Qwen3 14B Q8 | 8 of 15 | 15 of 15 |
| Qwen3 30B-A3B Q8 | 11 of 15 | 12 of 15 |

The model files are Ollama's `qwen3:14b-q8_0` and `qwen3:30b-a3b-q8_0`, loaded in
llama.cpp, not the Hugging Face files named in the main README. The 14B labels still
match the reference labels in `tweets_example.csv` exactly, and the probabilities
differ by at most 0.0213.

These 15 tweets are mostly hard cases, so do not use them to judge a model (see
"Check your results" in the main README).
