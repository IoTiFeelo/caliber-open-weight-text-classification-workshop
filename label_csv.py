#!/usr/bin/env python3
"""Label each tweet in a CSV as Relevant or Irrelevant with a local Qwen3 model.

Usage:
  python3 label_csv.py tweets_example.csv labels.csv --engine llamacpp
  python3 label_csv.py tweets_example.csv labels.csv --engine ollama --model hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0

The input CSV needs a `text` column, and ideally an `id` column. The prompt and
the labels are in the `prompt` folder. The output CSV gets one row per tweet.
Every raw server reply is also saved to <output>.raw.jsonl. If the run stops,
run the same command again: tweets already in the output are skipped.
Needs only Python 3.8+ (no extra packages).
"""
import argparse, csv, hashlib, io, json, math, os, re, sys, time, urllib.error, urllib.request

# ---------------------------------------------------------------------------
# Step 1. The prompt and the labels
# ---------------------------------------------------------------------------
# The instructions are in plain-text files, so you can edit them without
# touching the code: prompt/system.txt (the task instructions) and
# prompt/user_prefix.txt (the text placed just before every tweet).
# They are used exactly as written, spaces included: small changes (even a
# space) can change the answer on hard tweets. Only a final line break is
# ignored. prompt/labels.txt lists the labels the model can give.
# To keep several versions, copy the folder and use --prompt.
PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt")


def read_prompt_file(path):
    """Return the text of a prompt file exactly, except for a final line break."""
    if not os.path.exists(path):
        fail(f"cannot find the prompt file {path}.")
    with open(path, encoding="utf-8-sig", newline="") as f:  # -sig: ignore a BOM added by some editors
        text = f.read().replace("\r\n", "\n")  # Windows line breaks -> \n, so the text is the same everywhere
    text = text[:-1] if text.endswith("\n") else text
    if not text.strip():
        fail(f"the prompt file {path} is empty.")
    return text


def read_labels(path):
    """Return the labels in labels.txt as a list of (label, number or None)."""
    if not os.path.exists(path):
        fail(f"cannot find the labels file {path}.")
    labels = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                number, label = re.fullmatch(r"(?:(\d+)\s+)?(.+)", line).groups()  # e.g. "1 Relevant"
                labels.append((label, number))
    names = [label.lower() for label, _ in labels]
    numbers = [number for _, number in labels if number is not None]
    if len(labels) < 2:
        fail(f"{path} needs at least two labels, one per line.")
    if len(set(names)) < len(names) or len(set(numbers)) < len(numbers):
        fail(f"{path} has the same label or number twice.")
    return labels


# Qwen3's chat format, written out in full. The empty <think></think> block at
# the end means "no thinking": the model must answer straight away. We build
# the prompt ourselves so that Ollama and llama.cpp get exactly the same text,
# and no engine setting can turn thinking back on.
# This format is for Qwen models only. Other models need their own format.
TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

# ---------------------------------------------------------------------------
# Step 2. Generation settings
# ---------------------------------------------------------------------------
# temperature 0 = always pick the most likely next word, so runs repeat.
TEMPERATURE, SEED, TOP_K, TOP_P, MIN_P = 0, 1, 40, 0.95, 0.05
MAX_ANSWER_TOKENS = 16  # the answer is one word; this stops long replies
# The same settings as text, for the fingerprint (Step 5). Keep them in sync.
SETTINGS_TEXT = "temperature=0;seed=1;top_k=40;top_p=0.95;min_p=0.05;max_tokens=16"

COLUMNS = ["id", "label", "first_token_probability", "reply", "complete",
           "seconds", "engine", "model", "fingerprint"]


def fail(message):
    """Stop the script with a clear message."""
    sys.exit("Stopped: " + message)


def call_server(url, body=None):
    """Send one request to the local server (GET if no body) and return its JSON reply."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as e:  # the server answered, but with an error
        fail(f"the model server returned an error ({e.code}): {e.read().decode('utf-8', 'replace')}")
    except urllib.error.URLError as e:  # no server at this address
        fail(f"cannot reach the model server at {url} ({e.reason}).\n"
             "Is it running? See 'If the script cannot reach the server' in README.md.")
    if isinstance(reply, dict) and "error" in reply:
        fail(f"the model server returned an error: {reply['error']}")
    return reply


# ---------------------------------------------------------------------------
# Step 3. Ask the model about one tweet
# ---------------------------------------------------------------------------
def ask(engine, url, model, prompt):
    """Return (reply text, first-token probability, complete?, raw reply)."""
    if engine == "ollama":
        # raw=True: Ollama sends our prompt as it is, without adding its own template.
        raw = call_server(url + "/api/generate", {
            "model": model, "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": TEMPERATURE, "seed": SEED, "top_k": TOP_K,
                        "top_p": TOP_P, "min_p": MIN_P, "num_ctx": 4096,
                        "num_predict": MAX_ANSWER_TOKENS},
            "logprobs": True})
        reply, pieces = raw.get("response"), raw.get("logprobs") or []
        complete = raw.get("done_reason") == "stop"  # "length" = cut off at the limit
    else:
        # llama.cpp's /completion endpoint also takes the prompt as it is.
        # n_probs asks for the probability of each generated word piece.
        raw = call_server(url + "/completion", {
            "prompt": prompt, "temperature": TEMPERATURE, "seed": SEED,
            "top_k": TOP_K, "top_p": TOP_P, "min_p": MIN_P,
            "n_predict": MAX_ANSWER_TOKENS, "n_probs": 5, "cache_prompt": True})
        reply, pieces = raw.get("content"), raw.get("completion_probabilities") or []
        complete = raw.get("stop_type") in ("eos", "word")  # "limit" = cut off at the limit
    if not isinstance(reply, str):
        fail(f"the server's reply has no answer text: {json.dumps(raw)[:300]}")
    # Probability of the first word piece that is not blank (e.g. "Re" or "Ir").
    # It is the model's own probability for how its answer starts. It is not
    # the chance that the label is correct.
    first = next((p for p in pieces if str(p.get("token", "")).strip()), None)
    prob = round(math.exp(first["logprob"]), 4) if first and "logprob" in first else ""
    return reply, prob, complete, raw


# ---------------------------------------------------------------------------
# Step 4. Turn the model's reply into a label
# ---------------------------------------------------------------------------
# A word that turns a label around, e.g. "not relevant": up to 30 characters
# may come between it and the label, but no full stop or similar.
NEGATION = r"(?:\b(?:not|never|no|non)\b|n't\b)[^.;!?]{0,30}?"


def whole_word(label):
    """Pattern for the label as a whole word: "relevant" does not match inside "irrelevant"."""
    return r"(?<!\w)" + re.escape(label.lower()) + r"(?!\w)"


def to_label(reply, labels):
    """Return one of the labels, or "" if the reply is unclear (check by hand)."""
    x = re.sub(r"(?s)<think>.*?</think>", " ", reply, flags=re.I)  # drop any reasoning
    if "<think>" in x.lower():
        return ""  # reasoning that never finished is not an answer
    x = x.strip().lower().replace("\u2019", "'")
    for label, number in labels:
        if x == number:
            return label  # the reply is just the label's number, e.g. "1"
    found = [label for label, _ in labels if re.search(whole_word(label), x)]
    if len(found) != 1:
        return ""  # no label, or several: do not guess
    if re.search(NEGATION + whole_word(found[0]), x):  # e.g. "not relevant"
        others = [label for label, _ in labels if label != found[0]]
        return others[0] if len(others) == 1 else ""  # with two labels, "not X" means the other one
    return found[0]


# ---------------------------------------------------------------------------
# Step 5. Safety checks
# ---------------------------------------------------------------------------
# Words with a special meaning in Qwen's chat format. A tweet containing one
# could change the structure of the prompt, so we stop instead of sending it.
RESERVED = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]


def read_input(path):
    """Return the tweets as a list of {"id", "text"}, and whether the file had an id column."""
    if not os.path.exists(path):
        fail(f"cannot find the input file {path}.")
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-8-sig")  # -sig: ignore the BOM that Excel's "CSV UTF-8" adds
    except UnicodeDecodeError:
        fail(f"{path} is not saved as UTF-8, so accents and emojis would be read wrongly.\n"
             "In Excel: File > Save As > \"CSV UTF-8 (Comma delimited)\".")
    # Excel in many countries puts ; between columns instead of a comma.
    header = text.split("\n", 1)[0]
    sep = next((s for s in (",", ";", "\t") if s in header), ",")
    if sep != ",":
        print(f"Note: reading {path} with {'tabs' if sep == chr(9) else repr(sep)} between columns.", file=sys.stderr)
    # newline="" keeps line breaks inside tweets exactly as they are.
    table = [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=sep) if r]  # skip blank lines
    if not table:
        fail(f"{path} is empty.")
    names = [h.strip().lower() for h in table[0]]
    if names.count("text") != 1 or names.count("id") > 1:
        fail(f"{path} needs one column called `text` (and ideally one called `id`). "
             f"Its columns are: {', '.join(table[0])}")
    t = names.index("text")
    i = names.index("id") if "id" in names else None
    rows = [{"id": (r[i] if i < len(r) else "") if i is not None else str(n),
             "text": r[t] if t < len(r) else ""}
            for n, r in enumerate(table[1:], start=1)]
    if i is None:
        print("Note: there is no `id` column, so the rows are numbered 1, 2, 3... in the output.",
              file=sys.stderr)
    return rows, i is not None


def check_input(rows, path):
    """Stop if the input has no rows, empty texts, bad or repeated IDs, or reserved words."""
    if not rows:
        fail(f"{path} has no rows to label.")
    empty = [r["id"] for r in rows if not r["text"].strip()]
    if empty:
        fail(f"these rows have no text: {', '.join(empty[:10])}. Fill them in or remove them.")
    ids = [r["id"] for r in rows]
    bad = [i for i in ids if not i.strip() or "\n" in i or "\r" in i]
    if bad:
        fail(f"{len(bad)} rows have an empty ID or an ID with a line break.")
    # Excel keeps only 15 digits of a number: a tweet ID like 1291143677134475264
    # becomes 1.29114E+18 or 1291143677134470000. We need at least 3 such zeros
    # in total, so that real IDs that happen to end in 0 are not flagged.
    sci = [i for i in ids if re.fullmatch(r"\d+(\.\d+)?[eE]\+\d+", i.strip())]
    long = [i for i in ids if re.fullmatch(r"\d{16,}", i.strip())]
    zeros = long and all(re.fullmatch(r"\d{15}0+", i.strip()) for i in long) \
        and sum(len(i.strip()) - 15 for i in long) >= 3
    if sci or zeros:
        fail(f"the IDs look damaged by Excel (e.g. {(sci or long)[0]}). Excel keeps only 15 digits "
             "of long numbers, so the last digits are lost.\nUse the original file, or open it in "
             "Excel as described in README.md (\"Use your own data\").")
    seen, repeated = set(), set()
    for i in ids:
        (repeated if i in seen else seen).add(i)
    if repeated:
        fail(f"these IDs appear more than once: {', '.join(sorted(repeated)[:10])}")
    reserved = [r["id"] for r in rows if any(w in r["text"] for w in RESERVED)]
    if reserved:
        fail(f"these tweets contain words reserved by the chat format ({' '.join(RESERVED)}): "
             f"{', '.join(reserved[:10])}. Remove or change them in your input, and record that you did.")


def model_identity(engine, url, model):
    """Return (model name, exact description of the model the server will use)."""
    if engine == "ollama":
        tags = call_server(url + "/api/tags").get("models", [])
        match = [m for m in tags if m.get("name") in (model, model + ":latest")]
        if not match:
            fail(f"Ollama has no model called {model}. Download it first: ollama pull {model}")
        return model, f"ollama|{match[0]['name']}|digest={match[0].get('digest')}"
    # llama.cpp cannot give a digest of the model file, so we use its path, size and type.
    info = call_server(url + "/v1/models")["data"][0]
    meta = info.get("meta", {})
    path = call_server(url + "/props").get("model_path", "")
    return info.get("id", ""), (f"llama.cpp|{path}|size={meta.get('size')}"
                                f"|params={meta.get('n_params')}|type={meta.get('ftype')}")


def fingerprint(prompt, identity):
    """SHA-256 of everything that decides the answer: prompt (with the tweet), settings, model."""
    return hashlib.sha256("\x1f".join([prompt, SETTINGS_TEXT, identity]).encode("utf-8")).hexdigest()


def cut_damaged_tail(path):
    """If a crash left a half-written last line, move it to <path>.damaged and remove it."""
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        data = f.read()
    end = data.rfind(b"\n") + 1  # every complete line ends with a line break
    if end == len(data):
        return
    with open(path + ".damaged", "ab") as f:
        f.write(data[end:] + b"\n")
    with open(path, "r+b") as f:
        f.truncate(end)
    print(f"Note: removed a half-written last line from {path} (saved in {path}.damaged).", file=sys.stderr)


def load_done(path, expected):
    """Return {id: row} for finished tweets. Stop if the file is damaged or was made differently."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:  # a new output file
        cut_damaged_tail(path + ".raw.jsonl")
        return {}
    # Check the header before changing anything, so a file that is not one of
    # our outputs (e.g. a mistyped name) is never modified.
    with open(path, "rb") as f:
        first = f.readline().rstrip(b"\r\n")
    if first != ",".join(COLUMNS).encode():
        fail(f"{path} was not made by this version of the script. Use a new output file.")
    cut_damaged_tail(path)
    cut_damaged_tail(path + ".raw.jsonl")
    with open(path, newline="", encoding="utf-8") as f:
        lines = f.read().split("\n")[:-1]  # one record per line (see Step 7)
    done = {}
    for n, line in enumerate(lines[1:], start=2):
        row = next(csv.reader([line]), [])
        if len(row) != len(COLUMNS) or not re.fullmatch(r"[0-9a-f]{64}", row[-1]):
            fail(f"line {n} of {path} is damaged. Fix or remove it, or use a new output file.")
        done[row[0]] = dict(zip(COLUMNS, row))
    changed = [i for i, r in done.items() if i in expected and r["fingerprint"] != expected[i]]
    if changed:
        fail(f"{len(changed)} tweets in {path} were labelled with a different tweet text, prompt, "
             f"settings or model (e.g. ID {changed[0]}). Use a new output file.")
    return done


def main():
    # -----------------------------------------------------------------------
    # Step 6. Read the command line, the prompt and the tweets
    # -----------------------------------------------------------------------
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="CSV with a `text` column (and ideally an `id` column)")
    p.add_argument("output", help="CSV to write the labels to")
    p.add_argument("--engine", choices=["llamacpp", "ollama"], required=True)
    p.add_argument("--model", default="", help="Ollama model name (llama.cpp uses the model it was started with)")
    p.add_argument("--url", help="server address (default: llamacpp 127.0.0.1:8080, ollama 127.0.0.1:11434)")
    p.add_argument("--prompt", default=PROMPT_DIR,
                   help="folder with system.txt, user_prefix.txt and labels.txt "
                        "(default: the prompt folder next to this script)")
    a = p.parse_args()
    if a.engine == "ollama" and not a.model:
        p.error("--model is required with --engine ollama")
    # Check this before touching any file: writing to the input would damage it.
    if not os.path.exists(a.input):
        fail(f"cannot find the input file {a.input}.")
    if os.path.exists(a.output) and os.path.samefile(a.input, a.output):
        fail("the output file is the same as the input file. Choose another name, e.g. labels.csv.")
    system_prompt = read_prompt_file(os.path.join(a.prompt, "system.txt"))
    user_prefix = read_prompt_file(os.path.join(a.prompt, "user_prefix.txt"))
    labels = read_labels(os.path.join(a.prompt, "labels.txt"))
    url = (a.url or ("http://127.0.0.1:11434" if a.engine == "ollama" else "http://127.0.0.1:8080")).rstrip("/")

    rows, _ = read_input(a.input)
    check_input(rows, a.input)
    model_name, identity = model_identity(a.engine, url, a.model)
    prompts = {r["id"]: TEMPLATE.format(system=system_prompt, user=user_prefix + r["text"]) for r in rows}
    expected = {i: fingerprint(pr, identity) for i, pr in prompts.items()}

    # Skip tweets already labelled with exactly the same prompt, settings and model.
    done = load_done(a.output, expected)
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} tweets, {sum(r['id'] in done for r in rows)} already done, {len(todo)} to go",
          file=sys.stderr)

    # -----------------------------------------------------------------------
    # Step 7. Label each tweet and save it straight away
    # -----------------------------------------------------------------------
    results = {i: (r["label"], r["complete"]) for i, r in done.items()}
    new_file = not os.path.exists(a.output) or os.path.getsize(a.output) == 0
    with open(a.output, "a", newline="", encoding="utf-8") as out, \
         open(a.output + ".raw.jsonl", "a", encoding="utf-8") as rawlog:
        w = csv.writer(out, lineterminator="\n")
        if new_file:
            w.writerow(COLUMNS)
        for n, r in enumerate(todo, 1):
            t0 = time.time()
            reply, prob, complete, raw = ask(a.engine, url, a.model, prompts[r["id"]])
            secs = round(time.time() - t0, 2)
            label = to_label(reply, labels)
            # Keep the full server reply, so results can be checked later.
            rawlog.write(json.dumps({"id": r["id"], "response": raw}, ensure_ascii=False) + "\n")
            rawlog.flush()
            # One record per line: line breaks in the reply are written as \n
            # (the exact reply is in the .raw.jsonl file).
            shown = reply.strip().replace("\r", "\\r").replace("\n", "\\n")
            w.writerow([r["id"], label, prob, shown, "yes" if complete else "no",
                        secs, a.engine, model_name, expected[r["id"]]])
            out.flush()  # write to disk now, so a crash loses at most one tweet
            results[r["id"]] = (label, "yes" if complete else "no")
            note = "" if complete else ", cut off"
            print(f"[{n}/{len(todo)}] {r['id']}: {label or 'UNCLEAR, check by hand'}  "
                  f"(reply {shown!r}, p={prob}, {secs}s{note})", file=sys.stderr)

    # Tell the user which tweets need a look: no clear label, or an answer cut off.
    check = [r["id"] for r in rows if results[r["id"]][0] == "" or results[r["id"]][1] == "no"]
    if check:
        more = f" and {len(check) - 10} more" if len(check) > 10 else ""
        print(f"Done. {len(check)} of {len(rows)} tweets need checking by hand (no clear label, or "
              f"answer cut off): IDs {', '.join(check[:10])}{more}. See the `label` and `complete` "
              f"columns in {a.output}.", file=sys.stderr)
    else:
        print(f"Done. All {len(rows)} tweets have a clear label, in {a.output}.", file=sys.stderr)


if __name__ == "__main__":
    main()
