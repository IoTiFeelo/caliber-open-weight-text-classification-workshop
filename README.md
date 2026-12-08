# Label tweets with an open-weight model on your own computer

This folder lets you run a simple binary text classification example on your own
computer. Each tweet is labelled **Relevant** if it is about content moderation
(how social media platforms or governments screen, remove or flag what users post)
and **Irrelevant** otherwise. The task, prompt and data come from Gilardi, Alizadeh
and Kubli (2023), "ChatGPT outperforms crowd workers for text-annotation tasks",
*PNAS*. Here the labelling is done by open-weight Qwen3 models from Hugging Face,
run with **Ollama** or **llama.cpp** (pick one).

The authors' replication files (data and code) are on Harvard Dataverse:
https://doi.org/10.7910/DVN/PQYF6M

**Get the files:** on this GitHub page, click the green **Code** button → **Download ZIP**,
then unzip it.

| File | What it is |
|---|---|
| `tweets_example.csv` | 15 tweets from Gilardi et al.'s data, with reference labels from Qwen3 14B Q8, to test your setup |
| `label_csv.py` | Labels every tweet in a CSV (Python 3, no extra packages) |
| `label_csv.R` | The same script in R. Run it in a terminal, or in RStudio/Positron. It installs the R packages it needs the first time |
| `prompt/system.txt` | The instructions given to the model (Gilardi et al.'s wording) |
| `prompt/user_prefix.txt` | The text placed just before every tweet |
| `prompt/labels.txt` | The labels the model can give |
| `examples/` | Two example runs on `tweets_example.csv` (Qwen3 14B and 30B-A3B), to compare with yours |

## Quickest way to start

Let an AI assistant guide you. Either:

- **With a coding agent** (Claude Code, Codex, Gemini CLI, Kilo Code; see the end of
  this page): open this folder in the agent.
- **With a chatbot** (ChatGPT, Claude, Gemini): upload the files in this folder.

Then paste this:

> Explain what this folder contains and how I can get started on my computer.
> I use [Windows / Mac / Linux], with [how much] memory and [a GPU / no GPU].
> Answer in concise, plain English, one step at a time.

A chatbot can explain the files and the steps, but you run the commands yourself. An
agent can also run them for you. Most agents ask before running a command. You can
change this in their settings.

**Private data:** chatbots and coding agents (including Claude Code, Codex and
Gemini CLI, even when installed on your computer) send what they read to their
company's servers. Use them only with the example files. For private data, run the
scripts with a model on your own computer (step 2), and do not give the data to any
cloud chatbot or agent unless your ethics approval allows it. In Ollama, models with
`cloud` in their name also run on remote servers.

## What your computer needs

The model must fit in memory, with about 2 GB to spare. Disk space includes about
1–2 GB for Ollama or llama.cpp.

| Model | Memory (RAM or GPU memory) | Free disk | Without a GPU |
|---|---:|---:|---|
| 0.6B Q8 | 4 GB | 2 GB | Fast |
| 1.7B Q8 | 4 GB | 3 GB | Fine |
| 4B Q4 | 8 GB | 4 GB | Fine, about 1 second per tweet |
| 14B Q4 | 16 GB | 11 GB | Slow, several seconds per tweet |
| 14B Q8 | 24 GB | 18 GB | Very slow; use a GPU |

- **Mac with Apple Silicon (M1 or later):** works well, because the GPU uses the Mac's
  normal memory. A 16 GB Mac can run 14B Q4.
- **Intel Mac:** no usable GPU. Use 4B or smaller.
- **Windows or Linux with an NVIDIA GPU:** what matters is the GPU's own memory (VRAM).
  If the model does not fit, it still runs, partly on the CPU, but much more slowly.
  If you get an out-of-memory error, use a smaller model.
- **No GPU:** fine for 0.6B to 4B. A large CSV with 14B can take hours.

Speeds without a GPU are estimates.

## Before you start: Python or R, and a terminal

You need **one** of these:

- **Python 3.8 or later**, from https://www.python.org/downloads. On Windows, tick
  **"Add python.exe to PATH"** during the installation. No extra packages are needed.
- **R 4.1 or later**, from https://cran.r-project.org. The R script installs the
  packages it needs the first time you run it. On Linux, R builds these packages from
  source, which needs a compiler and two system libraries. On Ubuntu or Debian:
  `sudo apt install build-essential libcurl4-openssl-dev libssl-dev`.

Commands below are typed in a **terminal opened in this folder** (the unzipped one):

- **VS Code:** File → Open Folder, choose this folder, then Terminal → New Terminal.
- **Windows:** open the folder in File Explorer, right-click an empty space →
  **Open in Terminal**.
- **Mac:** open the Terminal app, type `cd ` (with a space), drag this folder into the
  window, and press Enter.
- **Linux:** right-click in the folder → **Open in Terminal**.

Check that it works by typing `python3 --version` or `Rscript --version`. On Windows,
type `python` instead of `python3` in all commands. If `Rscript` is not found on
Windows, use its full path with `&` in front (PowerShell needs it). The path depends
on your R version; look in `C:\Program Files\R\`:

```powershell
& "C:\Program Files\R\R-4.4.1\bin\Rscript.exe" --version
```

Use the same `& "…\Rscript.exe"` in place of `Rscript` in the commands below. R users
can also skip the terminal for labelling and use RStudio or Positron (see step 2).

## 1. Choose a model

Start with the smallest model to check that everything works, then move up.

| Model (Hugging Face name) | Download | What to expect |
|---|---:|---|
| `Qwen/Qwen3-0.6B-GGUF:Q8_0` | 0.6 GB | **Setup test only.** Runs anywhere, but answers "relevant" for almost everything |
| `Qwen/Qwen3-1.7B-GGUF:Q8_0` | 1.8 GB | Starts to separate tweets. Often answers "1"/"0" instead of words (the script handles this) |
| `Qwen/Qwen3-4B-GGUF:Q4_K_M` | 2.5 GB | Smallest useful model. Same label as the reference 14B Q8 labels on 11 of 15 example tweets |
| `Qwen/Qwen3-14B-GGUF:Q4_K_M` | 9 GB | Needs about 16 GB of memory |
| `Qwen/Qwen3-14B-GGUF:Q8_0` | 16 GB | The model that produced the reference labels in `tweets_example.csv`. Needs about 24 GB of memory |

**Q4 and Q8** are ways of compressing a model. Q8 keeps more detail; Q4 is about half
the size and faster, but a few answers can change.

## 2. Choose an engine

An engine runs the model on your computer and answers the script's requests. The
scripts in this folder work with two. Both can use the same model files from step 1
and should give the same labels.

| | Ollama | llama.cpp |
|---|---|---|
| Best for | Getting started | More settings; supports new models sooner |
| How you start it | Install it like any other app. It then starts by itself and keeps running in the background | Start it yourself with a command in a terminal each time, and keep that terminal open while labelling |
| Works on | Windows, Mac, Linux | Windows, Mac, Linux |
| Docs | https://docs.ollama.com | https://github.com/ggml-org/llama.cpp |

Ollama is built on llama.cpp and handles downloading and starting models for you.
If unsure, start with it.

The scripts do not support other engines, such as:

- **vLLM** (https://docs.vllm.ai) is built for servers with powerful GPUs that
  answer many requests at once. It runs on Linux (Windows only through WSL), and
  it does not yet work well with the compressed Q4 and Q8 model files from step 1.
- **LM Studio** (https://lmstudio.ai) is an app with windows and buttons where you
  can download models and chat with them, without using a terminal.

## 2a. Option A: Ollama

1. Install from https://ollama.com/download (Windows, Mac, Linux). It then runs in the
   background (if not, see "If the script cannot reach the server" below).
   You need version 0.12.11 or later (check with `ollama --version`). Older versions
   leave the `first_token_probability` column empty.
2. Download a model from Hugging Face:

   ```bash
   ollama pull hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0
   ```

3. Label the example tweets (use the same model name):

   ```bash
   python3 label_csv.py tweets_example.csv labels.csv --engine ollama --model hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0
   # or in R:
   Rscript label_csv.R tweets_example.csv labels.csv --engine=ollama --model=hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0
   ```

   **In RStudio or Positron:** open `label_csv.R`, check the settings at the top
   (`INPUT`, `OUTPUT`, `ENGINE`, `MODEL`) and click **Source**.

To try another model, download it with `ollama pull`, then change the model name
**and the output file** in the command. The script will not add answers from a
different model to an existing output file, so results never mix. For example:

```bash
ollama pull hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M
python3 label_csv.py tweets_example.csv labels_4b.csv --engine ollama --model hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M
# or in R (note the = signs):
Rscript label_csv.R tweets_example.csv labels_4b.csv --engine=ollama --model=hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M
```

In RStudio or Positron, change `MODEL` and `OUTPUT` at the top of the script instead.

## 2b. Option B: llama.cpp

1. Install:
   - Mac: `brew install llama.cpp`
   - Windows: `winget install llama.cpp`
   - Linux (or any system): download a ready-made build from
     https://github.com/ggml-org/llama.cpp/releases
     (CUDA for NVIDIA GPUs, Vulkan for other GPUs, CPU if you have no GPU)
2. Start the server with a model from Hugging Face. The first time, it downloads the
   model. Leave this terminal open:

   ```bash
   llama-server -hf Qwen/Qwen3-0.6B-GGUF:Q8_0 --ctx-size 4096 --port 8080
   ```

3. In a second terminal, label the example tweets:

   ```bash
   python3 label_csv.py tweets_example.csv labels.csv --engine llamacpp
   # or in R:
   Rscript label_csv.R tweets_example.csv labels.csv --engine=llamacpp
   ```

   **In RStudio or Positron:** open `label_csv.R`, set `ENGINE <- "llamacpp"` at the
   top and click **Source**.

To try another model, stop the server (Ctrl+C), start it with another name, and use
a **new output file**, e.g. `labels_4b.csv` (in RStudio or Positron, change `OUTPUT`).
The script will not add answers from a different model to an existing output file,
so results never mix.

While the server runs, you can also chat with the model at http://127.0.0.1:8080.

## 3. Check your results

`labels.csv` has one row per tweet:

| Column | Meaning |
|---|---|
| `label` | `Relevant` or `Irrelevant`. Empty if the reply was unclear: check by hand. At the end of a run, the script lists these tweets |
| `first_token_probability` | The model's probability (0 to 1) for the first word piece of its answer, e.g. "Re" or "Ir". It shows how sure the model was, **not** the chance that the label is correct |
| `reply` | The model's answer (line breaks shown as `\n`) |
| `complete` | `no` if the answer was cut off at the length limit: check by hand |
| `seconds` | Time for this tweet |
| `engine`, `model` | Which engine and model gave the answer |
| `fingerprint` | A code for the exact tweet, prompt, settings and model (see "If a run stops") |

How a reply becomes a label: if it names exactly one label (or its number, `1` or
`0`), that is the label. "Not relevant" counts as Irrelevant, and "not irrelevant" as
Relevant. If it names no label or both, `label` is left empty. The full replies are
saved, so you can always check.

Compare with `tweets_example.csv`:

- `ra_label` is the label from trained research assistants.
- `qwen3_14b_q8_label` and `qwen3_14b_q8_probability` are the labels and first-token probabilities from Qwen3 14B Q8.

The saved 14B Q8 run in `examples/` reproduced all 15 labels in
`qwen3_14b_q8_label`. Its first-token probabilities differed from the reference by
up to 0.0213. Results can vary with the model file, engine and hardware; see
`examples/README.md` and `examples/run_details.json` for the tested configuration.

**What has been tested:** the example runs in `examples/` used the Python script with
llama.cpp. The R script and Ollama were tested with simulated model replies only.
Running a real model through Ollama or R, and the RStudio/Positron **Source** button,
have not been tested yet.

These 15 tweets are mostly hard cases, picked to show where models fail: Qwen3 14B Q8
disagrees with the research assistants on 7 of them. Do not use them to judge a
model. In a separate run on the full set of 2,383 tweets (not included in this
folder), Qwen3 14B Q8 agreed with the research assistants 86.2% of the time.

## Use your own data

- Make a CSV with a `text` column and, ideally, an `id` column. Each `id` must be
  unique. Without an `id` column, the rows are numbered 1, 2, 3… in the output.
- **From Excel:** save with **File → Save As → CSV UTF-8**. Columns separated by `;`
  (as Excel does in many countries) are fine. The scripts stop and tell you if the
  file is not UTF-8.
- **Long IDs in Excel:** Excel keeps only 15 digits of a number, so a tweet ID like
  `1291143677134475264` becomes `1291143677134470000` as soon as you open the CSV.
  The scripts notice this and stop. To keep the IDs, do not double-click the CSV.
  Instead, in a new Excel sheet use **Data → From Text/CSV**, choose the file, click
  **Transform Data**, right-click the `id` column → **Change Type → Text**, then
  **Close & Load**. Now you can edit and save as CSV UTF-8 safely.
- The scripts stop if a text contains words that Qwen's chat format reserves
  (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`). Remove or change
  them yourself, and record that you did.
- To change the task, edit `prompt/system.txt` and `prompt/user_prefix.txt` (no
  code needed). They are used exactly as written, spaces included; only a final line
  break is ignored. Note that `user_prefix.txt` starts with a space. To keep several
  versions, copy the `prompt` folder, edit the copy, and add `--prompt my_prompt`
  (Python) or `--prompt=my_prompt` (R). Use a new output file for each version.
- If your labels are different, list them in `prompt/labels.txt`, one per line, and
  name the same labels in the prompt. More than two labels work too; "not X" is then
  left empty for you to check.
- The scripts are for **Qwen models**. They write Qwen's chat format themselves, with
  thinking turned off, so both engines get exactly the same text. Other model
  families (Llama, Gemma, …) need a different format.
- Temperature is 0: the model always gives its most likely answer.

## If the script cannot reach the server

The script says `cannot reach the model server` when no engine is running.

- **Ollama:** on Mac and Windows, open the Ollama app; its icon appears in the menu bar
  or system tray. On Linux, the installer usually starts it for you; if not, run
  `ollama serve` in a separate terminal and leave it open. To check, open
  http://127.0.0.1:11434 in a browser: it should say "Ollama is running".
- **llama.cpp:** the terminal with `llama-server` must stay open, and the model must
  have finished loading (it prints `server is listening`). If it says the address is
  already in use, another server is running: start it with `--port 8081` and add
  the address to the labelling command: `--url http://127.0.0.1:8081` in Python,
  `--url=http://127.0.0.1:8081` in R.

## If a run stops

Run the same command again (in RStudio or Positron, click **Source** again). Tweets
already in the output CSV are skipped. Every full
server reply is also saved in `labels.csv.raw.jsonl`.

- **Same setup only.** Each row has a fingerprint of the tweet, prompt, settings and
  model. If any of these changed, the script stops and asks you to use a new output
  file, so old and new answers never mix. With Ollama, the model is identified by its
  file digest. With llama.cpp, only by its file path, size and type.
- **Crashes.** If a crash left a half-written last line, the script moves it to
  `labels.csv.damaged` and labels that tweet again. If a line in the middle is
  damaged, the script stops.

**Before you share or open outputs:** the output files contain your texts and the
model's replies. The `.gitignore` file stops Git from adding `labels*.csv`,
`*.raw.jsonl` and `*.damaged` files, but only for files not already added. If you
label untrusted texts, be careful opening the output in Excel: a reply starting
with `=` can act as a formula.

## Speed

On the test machine (NVIDIA GB10), the 14B Q8 model takes about 0.25 seconds per tweet, and
the 0.6B model about 0.02 seconds. A laptop is slower: expect up to a few seconds per
tweet with the 14B model. The scripts send one tweet at a time. Sending several
at once was not faster in testing.

## Useful resources

### New to VS Code or the terminal

- VS Code, getting started: https://code.visualstudio.com/docs/introvideos/basics
- The terminal inside VS Code: https://code.visualstudio.com/docs/terminal/basics
- Python in VS Code: https://code.visualstudio.com/docs/python/python-tutorial
- R in VS Code: https://code.visualstudio.com/docs/languages/r
- Positron, an editor for R and Python, may suit R users better: https://positron.posit.co

### Coding agents

An agent can install things, run the scripts and fix errors for you. Start by
asking it: "Explain what `label_csv.py` does, step by step." Check current prices
on each site.

- Claude Code (Claude subscription), in the terminal or VS Code: https://code.claude.com/docs
- Codex (ChatGPT subscription), in the terminal or VS Code: https://github.com/openai/codex
- Gemini CLI (Google account): https://github.com/google-gemini/gemini-cli
- Kilo Code, a VS Code extension that works with many models, including a local
  Ollama or llama.cpp model: https://kilo.ai

### Open-weight models

- Ollama documentation: https://docs.ollama.com
- Using Hugging Face models with Ollama: https://huggingface.co/docs/hub/ollama
- What GGUF files (and Q4, Q8) are: https://huggingface.co/docs/hub/gguf
- Which files fit your computer: sign in to Hugging Face, add your hardware at
  https://huggingface.co/settings/local-apps, and model pages will show what fits

### Papers

- The original study: Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT
  outperforms crowd workers for text-annotation tasks. *PNAS*, 120(30).
  https://doi.org/10.1073/pnas.2305016120
- How to choose a model: Stoltz, D. S., Taylor, M. A., & Kumar, S. (2026). Selecting
  language models for social science: Start small, start open, and validate.
  arXiv:2601.10926. https://arxiv.org/abs/2601.10926
