#!/usr/bin/env Rscript
# Label each tweet in a CSV as Relevant or Irrelevant with a local Qwen3 model.
# R copy of label_csv.py: same prompt, settings, rules, checks and output.
#
# Two ways to run it:
# - In RStudio or Positron: fill in the settings just below, then click "Source".
# - In a terminal:
#     Rscript label_csv.R tweets_example.csv labels.csv --engine=llamacpp
#     Rscript label_csv.R tweets_example.csv labels.csv --engine=ollama --model=hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0
#
# The input CSV needs a `text` column, and ideally an `id` column. The prompt
# and the labels are in the `prompt` folder. Every raw server reply is also
# saved to <output>.raw.jsonl. If the run stops, run it again: tweets already
# in the output are skipped. Missing R packages are installed the first time.

# ---------------------------------------------------------------------------
# Settings for RStudio or Positron
# ---------------------------------------------------------------------------
# Fill these in, then click "Source". File names are relative to the folder of
# this script. From a terminal, the command line is used instead.
INPUT  <- "tweets_example.csv"
OUTPUT <- "labels.csv"
ENGINE <- "ollama"                           # "ollama" or "llamacpp"
MODEL  <- "hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0"  # Ollama only: llama.cpp uses the model it was started with

# Install the packages this script needs, if they are missing (one time only).
local({
  needed <- c("httr2", "jsonlite", "readr", "digest")
  missing <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) {
    message("Installing missing R packages (one time only): ", paste(missing, collapse = ", "))
    repos <- getOption("repos")
    if (is.null(repos) || any(repos == "@CRAN@")) repos <- "https://cloud.r-project.org"
    lib <- Sys.getenv("R_LIBS_USER")  # your own package folder, if R's main one is not writable
    if (file.access(.libPaths()[1], 2) != 0 && nzchar(lib)) {
      dir.create(lib, recursive = TRUE, showWarnings = FALSE)
      .libPaths(c(lib, .libPaths()))
    }
    try(install.packages(missing, repos = repos))
    still <- missing[!vapply(missing, requireNamespace, logical(1), quietly = TRUE)]
    if (length(still))
      stop("Stopped: could not install the R packages ", paste(still, collapse = ", "),
           ". Run this line in R, then try again:\n  install.packages(c(\"",
           paste(still, collapse = "\", \""), "\"))", call. = FALSE)
  }
})
suppressPackageStartupMessages({ library(httr2); library(jsonlite) })

# The folder this script is in, so the prompt folder is found wherever R was started.
script_dir <- function() {
  f <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))
  if (length(f)) return(dirname(normalizePath(f[1])))  # Rscript label_csv.R
  for (i in rev(seq_len(sys.nframe()))) {               # the "Source" button, or source("label_csv.R")
    of <- sys.frame(i)$ofile
    if (!is.null(of)) return(dirname(normalizePath(of)))
  }
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    p <- rstudioapi::getSourceEditorContext()$path      # running the lines one by one in RStudio
    if (nzchar(p)) return(dirname(normalizePath(p)))
  }
  getwd()
}
HERE <- script_dir()

# ---------------------------------------------------------------------------
# Step 1. The prompt and the labels
# ---------------------------------------------------------------------------
# The instructions are in plain-text files, so you can edit them without
# touching the code: prompt/system.txt (the task instructions) and
# prompt/user_prefix.txt (the text placed just before every tweet).
# They are used exactly as written, spaces included: small changes (even a
# space) can change the answer on hard tweets. Only a final line break is
# ignored. prompt/labels.txt lists the labels the model can give.
# To keep several versions, copy the folder and use --prompt=FOLDER.

# Return the text of a prompt file exactly, except for a final line break.
read_prompt_file <- function(path) {
  if (!file.exists(path)) fail("cannot find the prompt file ", path, ".")
  text <- rawToChar(readBin(path, "raw", file.size(path)))
  Encoding(text) <- "UTF-8"
  if (startsWith(text, "\ufeff")) text <- substring(text, 2)  # ignore a BOM added by some editors
  text <- gsub("\r\n", "\n", text, fixed = TRUE)  # Windows line breaks -> \n, so the text is the same everywhere
  if (endsWith(text, "\n")) text <- substr(text, 1, nchar(text) - 1)
  if (!nzchar(trimws(text))) fail("the prompt file ", path, " is empty.")
  text
}

# Return the labels in labels.txt as a data frame: label, number (NA if none).
read_labels <- function(path) {
  if (!file.exists(path)) fail("cannot find the labels file ", path, ".")
  lines <- readLines(path, encoding = "UTF-8", warn = FALSE)
  if (length(lines) && startsWith(lines[1], "\ufeff")) lines[1] <- substring(lines[1], 2)  # BOM
  lines <- trimws(lines)
  lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
  has_number <- grepl("^[0-9]+\\s+", lines, perl = TRUE)  # e.g. "1 Relevant"
  labels <- data.frame(label = sub("^[0-9]+\\s+", "", lines, perl = TRUE),
                       number = ifelse(has_number, sub("^([0-9]+)\\s+.*$", "\\1", lines, perl = TRUE), NA),
                       stringsAsFactors = FALSE)
  if (nrow(labels) < 2) fail(path, " needs at least two labels, one per line.")
  if (anyDuplicated(tolower(labels$label)) || anyDuplicated(na.omit(labels$number)))
    fail(path, " has the same label or number twice.")
  labels
}

# Qwen3's chat format, written out in full. The empty <think></think> block at
# the end means "no thinking": the model must answer straight away. We build
# the prompt ourselves so that Ollama and llama.cpp get exactly the same text,
# and no engine setting can turn thinking back on.
# This format is for Qwen models only. Other models need their own format.
build_prompt <- function(text, system_prompt, user_prefix) {
  paste0("<|im_start|>system\n", system_prompt, "<|im_end|>\n",
         "<|im_start|>user\n", user_prefix, text, "<|im_end|>\n",
         "<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

# ---------------------------------------------------------------------------
# Step 2. Generation settings
# ---------------------------------------------------------------------------
# temperature 0 = always pick the most likely next word, so runs repeat.
SETTINGS <- list(temperature = 0, seed = 1, top_k = 40, top_p = 0.95, min_p = 0.05)
MAX_ANSWER_TOKENS <- 16  # the answer is one word; this stops long replies
# The same settings as text, for the fingerprint (Step 5). Keep them in sync.
SETTINGS_TEXT <- "temperature=0;seed=1;top_k=40;top_p=0.95;min_p=0.05;max_tokens=16"

COLUMNS <- c("id", "label", "first_token_probability", "reply", "complete",
             "seconds", "engine", "model", "fingerprint")

# Stop the script with a clear message.
fail <- function(...) stop(paste0("Stopped: ", ...), call. = FALSE)

# Send one request to the local server (GET if no body) and return list(reply, text).
call_server <- function(url, body = NULL) {
  req <- request(url) |> req_timeout(600) |> req_error(is_error = function(resp) FALSE)
  if (!is.null(body)) req <- req_body_json(req, body, auto_unbox = TRUE)
  resp <- tryCatch(req_perform(req), httr2_failure = function(e)  # no server at this address
    fail("cannot reach the model server at ", url, ". Is it running? See 'If the script cannot reach the server' in README.md."))
  text <- resp_body_string(resp)
  if (resp_status(resp) >= 400)  # the server answered, but with an error
    fail("the model server returned an error (", resp_status(resp), "): ", text)
  reply <- fromJSON(text, simplifyVector = FALSE)
  if (!is.null(reply$error)) fail("the model server returned an error: ", reply$error)
  list(reply = reply, text = text)
}

# ---------------------------------------------------------------------------
# Step 3. Ask the model about one tweet
# ---------------------------------------------------------------------------
ask <- function(engine, url, model, prompt) {
  if (engine == "ollama") {
    # raw = TRUE: Ollama sends our prompt as it is, without adding its own template.
    res <- call_server(paste0(url, "/api/generate"), list(
      model = model, prompt = prompt, raw = TRUE, stream = FALSE,
      options = c(SETTINGS, num_ctx = 4096, num_predict = MAX_ANSWER_TOKENS),
      logprobs = TRUE))
    reply <- res$reply$response
    pieces <- res$reply$logprobs
    complete <- identical(res$reply$done_reason, "stop")  # "length" = cut off at the limit
  } else {
    # llama.cpp's /completion endpoint also takes the prompt as it is.
    # n_probs asks for the probability of each generated word piece.
    res <- call_server(paste0(url, "/completion"), c(
      list(prompt = prompt), SETTINGS,
      list(n_predict = MAX_ANSWER_TOKENS, n_probs = 5, cache_prompt = TRUE)))
    reply <- res$reply$content
    pieces <- res$reply$completion_probabilities
    complete <- isTRUE(res$reply$stop_type %in% c("eos", "word"))  # "limit" = cut off at the limit
  }
  if (!is.character(reply)) fail("the server's reply has no answer text: ", substr(res$text, 1, 300))
  # Probability of the first word piece that is not blank (e.g. "Re" or "Ir").
  # It is the model's own probability for how its answer starts. It is not
  # the chance that the label is correct.
  first <- Find(function(p) nzchar(trimws(if (is.null(p$token)) "" else p$token)), pieces)
  prob <- if (is.null(first$logprob)) NA else round(exp(first$logprob), 4)
  list(reply = reply, prob = prob, complete = complete, raw_text = res$text)
}

# ---------------------------------------------------------------------------
# Step 4. Turn the model's reply into a label
# ---------------------------------------------------------------------------
# A word that turns a label around, e.g. "not relevant": up to 30 characters
# may come between it and the label, but no full stop or similar.
NEGATION <- "(?:\\b(?:not|never|no|non)\\b|n't\\b)[^.;!?]{0,30}?"

# Pattern for the label as a whole word: "relevant" does not match inside "irrelevant".
whole_word <- function(label) paste0("(?<!\\w)\\Q", tolower(label), "\\E(?!\\w)")

# Return one of the labels, or "" if the reply is unclear (check by hand).
to_label <- function(reply, labels) {
  x <- gsub("(?s)<think>.*?</think>", " ", reply, perl = TRUE, ignore.case = TRUE)  # drop any reasoning
  if (grepl("<think>", x, ignore.case = TRUE)) return("")  # unfinished reasoning is not an answer
  x <- gsub("\u2019", "'", tolower(trimws(x)), fixed = TRUE)  # curly apostrophe -> straight
  hit <- which(!is.na(labels$number) & labels$number == x)
  if (length(hit)) return(labels$label[hit[1]])  # the reply is just the label's number, e.g. "1"
  found <- labels$label[vapply(labels$label, function(l) grepl(whole_word(l), x, perl = TRUE), logical(1))]
  if (length(found) != 1) return("")  # no label, or several: do not guess
  if (grepl(paste0(NEGATION, whole_word(found)), x, perl = TRUE)) {  # e.g. "not relevant"
    others <- setdiff(labels$label, found)
    return(if (length(others) == 1) others else "")  # with two labels, "not X" means the other one
  }
  found
}

# ---------------------------------------------------------------------------
# Step 5. Safety checks
# ---------------------------------------------------------------------------
# Words with a special meaning in Qwen's chat format. A tweet containing one
# could change the structure of the prompt, so we stop instead of sending it.
RESERVED <- c("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")

# Return the tweets as a data frame with columns id and text.
read_input <- function(path) {
  if (!file.exists(path)) fail("cannot find the input file ", path, ".")
  text <- tryCatch(rawToChar(readBin(path, "raw", file.size(path))), error = function(e) NA)
  if (is.na(text) || !validUTF8(text))
    fail(path, " is not saved as UTF-8, so accents and emojis would be read wrongly.\n",
         "In Excel: File > Save As > \"CSV UTF-8 (Comma delimited)\".")
  if (!nzchar(trimws(text))) fail(path, " is empty.")
  # Excel in many countries puts ; between columns instead of a comma.
  Encoding(text) <- "UTF-8"
  end <- regexpr("\n", text, fixed = TRUE)
  header <- if (end > 0) substr(text, 1, end) else text
  sep <- c(",", ";", "\t")[vapply(c(",", ";", "\t"), grepl, logical(1), x = header, fixed = TRUE)][1]
  if (is.na(sep)) sep <- ","
  if (sep != ",") message("Note: reading ", path, " with ", if (sep == "\t") "tabs" else "';'", " between columns.")
  # readr, not read.csv: read.csv drops the "\r" inside tweets, which changes the text.
  # Every column is read as text, nothing is turned into NA, spaces around a
  # text are kept (as in Python), and column names are not changed (so two
  # `id` columns are caught below).
  rows <- readr::read_delim(path, delim = sep, col_types = readr::cols(.default = "c"), na = character(),
                            trim_ws = FALSE, name_repair = "minimal", progress = FALSE)
  rows <- as.data.frame(rows)
  cols <- tolower(trimws(names(rows)))
  if (sum(cols == "text") != 1 || sum(cols == "id") > 1)
    fail(path, " needs one column called `text` (and ideally one called `id`). ",
         "Its columns are: ", paste(names(rows), collapse = ", "))
  text <- rows[[which(cols == "text")]]
  id <- if ("id" %in% cols) rows[[which(cols == "id")]] else as.character(seq_len(nrow(rows)))
  if (!"id" %in% cols) message("Note: there is no `id` column, so the rows are numbered 1, 2, 3... in the output.")
  data.frame(id = ifelse(is.na(id), "", id), text = ifelse(is.na(text), "", text), stringsAsFactors = FALSE)
}

# Stop if the input has no rows, empty texts, bad or repeated IDs, or reserved words.
check_input <- function(rows, path) {
  if (nrow(rows) == 0) fail(path, " has no rows to label.")
  empty <- rows$id[!nzchar(trimws(rows$text))]
  if (length(empty)) fail("these rows have no text: ", paste(head(empty, 10), collapse = ", "),
                          ". Fill them in or remove them.")
  ids <- trimws(rows$id)
  bad <- !nzchar(ids) | grepl("[\r\n]", rows$id)
  if (any(bad)) fail(sum(bad), " rows have an empty ID or an ID with a line break.")
  # Excel keeps only 15 digits of a number: a tweet ID like 1291143677134475264
  # becomes 1.29114E+18 or 1291143677134470000. We need at least 3 such zeros
  # in total, so that real IDs that happen to end in 0 are not flagged.
  sci <- ids[grepl("^[0-9]+(\\.[0-9]+)?[eE]\\+[0-9]+$", ids)]
  long <- ids[grepl("^[0-9]{16,}$", ids)]
  zeros <- length(long) > 0 && all(grepl("^[0-9]{15}0+$", long)) && sum(nchar(long) - 15) >= 3
  if (length(sci) || zeros)
    fail("the IDs look damaged by Excel (e.g. ", c(sci, long)[1], "). Excel keeps only 15 digits ",
         "of long numbers, so the last digits are lost.\nUse the original file, or open it in ",
         "Excel as described in README.md (\"Use your own data\").")
  repeated <- unique(rows$id[duplicated(rows$id)])
  if (length(repeated)) fail("these IDs appear more than once: ", paste(head(sort(repeated), 10), collapse = ", "))
  has_reserved <- Reduce(`|`, lapply(RESERVED, function(w) grepl(w, rows$text, fixed = TRUE)))
  if (any(has_reserved))
    fail("these tweets contain words reserved by the chat format (", paste(RESERVED, collapse = " "), "): ",
         paste(head(rows$id[has_reserved], 10), collapse = ", "),
         ". Remove or change them in your input, and record that you did.")
}

# Return list(name, identity): an exact description of the model the server will use.
model_identity <- function(engine, url, model) {
  if (engine == "ollama") {
    tags <- call_server(paste0(url, "/api/tags"))$reply$models
    match <- Find(function(m) m$name %in% c(model, paste0(model, ":latest")), tags)
    if (is.null(match)) fail("Ollama has no model called ", model, ". Download it first: ollama pull ", model)
    return(list(name = model, identity = paste0("ollama|", match$name, "|digest=", match$digest)))
  }
  # llama.cpp cannot give a digest of the model file, so we use its path, size and type.
  info <- call_server(paste0(url, "/v1/models"))$reply$data[[1]]
  path <- call_server(paste0(url, "/props"))$reply$model_path
  num <- function(x) if (is.null(x)) "None" else format(x, scientific = FALSE)  # same text as Python
  list(name = info$id, identity = paste0("llama.cpp|", path, "|size=", num(info$meta$size),
                                         "|params=", num(info$meta$n_params), "|type=", info$meta$ftype))
}

# SHA-256 of everything that decides the answer: prompt (with the tweet), settings, model.
fingerprint <- function(prompt, identity) {
  digest::digest(enc2utf8(paste(prompt, SETTINGS_TEXT, identity, sep = "\x1f")),
                 algo = "sha256", serialize = FALSE)
}

# If a crash left a half-written last line, move it to <path>.damaged and remove it.
cut_damaged_tail <- function(path) {
  if (!file.exists(path)) return(invisible())
  data <- readBin(path, "raw", file.size(path))
  breaks <- which(data == as.raw(10))  # every complete line ends with a line break
  end <- if (length(breaks)) max(breaks) else 0
  if (end == length(data)) return(invisible())
  con <- file(paste0(path, ".damaged"), "ab"); writeBin(c(data[(end + 1):length(data)], as.raw(10)), con); close(con)
  con <- file(path, "wb"); writeBin(data[seq_len(end)], con); close(con)
  message("Note: removed a half-written last line from ", path, " (saved in ", path, ".damaged).")
}

# Return a data frame of finished tweets. Stop if the file is damaged or was made differently.
load_done <- function(path, expected) {
  if (!file.exists(path) || file.size(path) == 0) {  # a new output file
    cut_damaged_tail(paste0(path, ".raw.jsonl"))
    return(NULL)
  }
  # Check the header before changing anything, so a file that is not one of
  # our outputs (e.g. a mistyped name) is never modified.
  first <- sub("\r$", "", readLines(path, n = 1, warn = FALSE))
  if (!identical(first, paste(COLUMNS, collapse = ",")))
    fail(path, " was not made by this version of the script. Use a new output file.")
  cut_damaged_tail(path)
  cut_damaged_tail(paste0(path, ".raw.jsonl"))
  lines <- readLines(path, encoding = "UTF-8", warn = FALSE)  # one record per line (see Step 7)
  if (length(lines) <= 1) return(NULL)
  body <- lines[-1]
  counts <- count.fields(textConnection(body), sep = ",", quote = "\"", comment.char = "", blank.lines.skip = FALSE)
  bad <- which(is.na(counts) | counts != length(COLUMNS))
  if (length(bad)) fail("line ", bad[1] + 1, " of ", path, " is damaged. Fix or remove it, or use a new output file.")
  done <- read.table(text = body, sep = ",", quote = "\"", colClasses = "character", col.names = COLUMNS,
                     comment.char = "", na.strings = character(), encoding = "UTF-8")
  bad <- which(!grepl("^[0-9a-f]{64}$", done$fingerprint))
  if (length(bad)) fail("line ", bad[1] + 1, " of ", path, " is damaged. Fix or remove it, or use a new output file.")
  known <- done[done$id %in% names(expected), ]
  changed <- known$id[known$fingerprint != expected[known$id]]
  if (length(changed))
    fail(length(changed), " tweets in ", path, " were labelled with a different tweet text, prompt, ",
         "settings or model (e.g. ID ", changed[1], "). Use a new output file.")
  done
}

# ---------------------------------------------------------------------------
# Step 6. Read the command line (or the settings at the top), the prompt and the tweets
# ---------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0 && interactive()) {  # run from RStudio or Positron: use the settings at the top
  in_folder <- function(p) if (grepl("^(/|~|[A-Za-z]:)", p)) p else file.path(HERE, p)
  args <- c(in_folder(INPUT), in_folder(OUTPUT), paste0("--engine=", ENGINE), paste0("--model=", MODEL))
}
flag <- function(name, default = "") {
  hit <- grep(paste0("^--", name, "="), args, value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[1]) else default
}
files <- args[!startsWith(args, "--")]
engine <- flag("engine")
model <- flag("model")  # Ollama model name; llama.cpp uses the model it was started with
if (length(files) != 2 || !engine %in% c("llamacpp", "ollama") || (engine == "ollama" && model == "")) {
  stop("Usage: Rscript label_csv.R input.csv output.csv --engine=llamacpp|ollama ",
       "[--model=NAME, required for ollama] [--url=...] [--prompt=FOLDER]\n",
       "In RStudio or Positron, fill in the settings at the top of the script instead.", call. = FALSE)
}
url <- sub("/$", "", flag("url", if (engine == "ollama") "http://127.0.0.1:11434" else "http://127.0.0.1:8080"))
input <- files[1]; output <- files[2]
# Check this before touching any file: writing to the input would damage it.
# (This compares the full paths, which catches the usual mistake of typing the same name twice.)
if (!file.exists(input)) fail("cannot find the input file ", input, ".")
if (file.exists(output) && normalizePath(input) == normalizePath(output))
  fail("the output file is the same as the input file. Choose another name, e.g. labels.csv.")
prompt_dir <- flag("prompt", file.path(HERE, "prompt"))
system_prompt <- read_prompt_file(file.path(prompt_dir, "system.txt"))
user_prefix <- read_prompt_file(file.path(prompt_dir, "user_prefix.txt"))
labels <- read_labels(file.path(prompt_dir, "labels.txt"))

rows <- read_input(input)
check_input(rows, input)
m <- model_identity(engine, url, model)
prompts <- setNames(vapply(rows$text, build_prompt, "", system_prompt = system_prompt,
                           user_prefix = user_prefix), rows$id)
expected <- setNames(vapply(prompts, fingerprint, "", identity = m$identity), rows$id)

# Skip tweets already labelled with exactly the same prompt, settings and model.
done <- load_done(output, expected)
todo <- rows[!rows$id %in% done$id, ]
message(nrow(rows), " tweets, ", sum(rows$id %in% done$id), " already done, ", nrow(todo), " to go")

# ---------------------------------------------------------------------------
# Step 7. Label each tweet and save it straight away
# ---------------------------------------------------------------------------
# Tweets to check by hand: no clear label, or an answer cut off.
to_check <- done$id[done$label == "" | done$complete == "no"]
if (!file.exists(output) || file.size(output) == 0) cat(paste(COLUMNS, collapse = ","), "\n", file = output, sep = "")
for (i in seq_len(nrow(todo))) {
  id <- todo$id[i]
  t0 <- Sys.time()
  a <- ask(engine, url, model, prompts[[id]])
  secs <- round(as.numeric(Sys.time() - t0, units = "secs"), 2)
  label <- to_label(a$reply, labels)
  # Keep the full server reply, so results can be checked later.
  cat('{"id":', toJSON(id, auto_unbox = TRUE), ',"response":', gsub("[\r\n]", "", a$raw_text), "}\n",
      file = paste0(output, ".raw.jsonl"), append = TRUE, sep = "")
  # One record per line: line breaks in the reply are written as \n
  # (the exact reply is in the .raw.jsonl file).
  shown <- gsub("\n", "\\n", gsub("\r", "\\r", trimws(a$reply), fixed = TRUE), fixed = TRUE)
  write.table(data.frame(id, label, a$prob, shown, if (a$complete) "yes" else "no",
                         secs, engine, m$name, expected[[id]]),
              output, append = TRUE, sep = ",", row.names = FALSE, col.names = FALSE,
              qmethod = "double", na = "", eol = "\n", fileEncoding = "UTF-8")
  if (label == "" || !a$complete) to_check <- c(to_check, id)
  note <- if (a$complete) "" else ", cut off"
  message(sprintf("[%d/%d] %s: %s  (reply '%s', p=%s, %ss%s)", i, nrow(todo), id,
                  if (nzchar(label)) label else "UNCLEAR, check by hand", shown, a$prob, secs, note))
}

# Tell the user which tweets need a look.
check <- rows$id[rows$id %in% to_check]
if (length(check)) {
  more <- if (length(check) > 10) paste0(" and ", length(check) - 10, " more") else ""
  message("Done. ", length(check), " of ", nrow(rows), " tweets need checking by hand (no clear label, or ",
          "answer cut off): IDs ", paste(head(check, 10), collapse = ", "), more,
          ". See the `label` and `complete` columns in ", output, ".")
} else {
  message("Done. All ", nrow(rows), " tweets have a clear label, in ", output, ".")
}
