# Messenger Persona Bot

**Fine-tuning a language model on my own Facebook Messenger history to build a chatbot that talks like me — in Polish.**

> **Status: ✅ Working.** 254,546 raw messages parsed and scrubbed into 7,792 training
> examples; QLoRA fine-tune complete. Validation perplexity **38.1 → 18.0**. Sample
> conversation and analysis under [Results](#results).

---

## Overview

Three years of my Facebook Messenger conversations, exported and turned into a supervised
fine-tuning dataset, used to adapt a pretrained Polish language model into a chatbot that
reproduces my conversational style — my phrasing, message rhythm, punctuation habits, and humour.

The bot runs as a terminal REPL. It is deliberately **not** deployed to Messenger; this is a
learning and portfolio project, and the training data contains other people's private messages.

**What it is:** a style-transfer problem solved with parameter-efficient fine-tuning.
**What it is not:** a system that knows facts about my life. It imitates *how* I write, not *what*
I know — a distinction covered under [Limitations](#limitations).

---

## Why this problem is interesting

On the surface this is "fine-tune an LLM on a chat log." In practice almost all of the difficulty
sits in places that have nothing to do with the model:

**The data is corrupted by default.** Meta's export writes UTF-8 bytes as if they were latin-1, so
every Polish diacritic arrives mangled — `Cześć` lands on disk as `CzeÅÄ`. Train on that
and you get a model fluent in a language that doesn't exist. It's a one-line fix that's invisible
until you go looking for it.

**There is no ground truth for "a conversation."** People burst-type four messages in a row. They
reply three days later. Threads have three participants talking past each other. Deciding what
counts as a turn, and where one conversation ends and the next begins, is a modelling decision made
in the preprocessing layer — and it shapes results more than any hyperparameter.

**The obvious failure mode may not be your failure mode.** Chat corpora are supposed to collapse
onto filler — train naively and the model learns that the optimal response to anything is `ok`.
I built the pipeline expecting to aggressively downsample short replies, then measured it: my top
20 distinct strings account for **5.0%** of everything I send, and 80% of my messages appear exactly
once. The standard mitigation would have been solving a problem I don't have, at the cost of making
the model unnaturally verbose. Measuring the assumption changed the design.

**The dataset is four orders of magnitude too small to pretrain on.** Three years of chat is a few
megabytes of text. Coherent Polish generation needs ~100 GB+. This constraint is what forces the
entire architecture of the solution.

**There is no accuracy metric.** "Does this sound like me?" has no closed form. Evaluation has to be
constructed rather than imported.

**It has to fit in 4 GB of VRAM.** Training runs on a laptop RTX 3050. Every configuration choice
is downstream of that ceiling.

---

## Approach

The project is built in two deliberate stages: one to understand the architecture, one to get a
result. Both are kept, because the contrast between them *is* the finding.

### Stage 1 — A GPT implemented from scratch

A small decoder-only transformer (~10–15M parameters) written by hand in PyTorch: multi-head causal
self-attention, pre-LayerNorm residual blocks, learned positional embeddings, tied output head. It
is trained from random initialisation on my chat history with a custom BPE tokenizer fitted to
Polish.

**This is expected to produce Polish-shaped gibberish**, and that is the point. Training it makes
the data-scale argument empirically rather than rhetorically — the train/validation loss curves show
the model memorising a few megabytes of text rather than learning language. Understanding *why* it
fails is the prerequisite for understanding why Stage 2 is built the way it is.

Planned ablations: naive attention vs. `scaled_dot_product_attention`, removing positional
embeddings entirely, and scaling depth to demonstrate validation loss getting *worse* with more
capacity at this data volume.

### Stage 2 — QLoRA fine-tuning of a pretrained Polish model

The approach that actually works. A pretrained Polish-native base model is quantised to 4-bit and
adapted with LoRA, training a small number of low-rank adapter matrices while the base weights stay
frozen. Loss is masked to my turns only — the model is never trained to imitate the people I'm
talking to.

This is what makes the project feasible on consumer hardware: full fine-tuning of even a 1.5B
parameter model needs far more than 4 GB, while a 4-bit base plus LoRA adapters fits comfortably,
and the resulting adapter checkpoint is ~50 MB rather than several gigabytes.

---

## The data pipeline

Four stages, each verified by assertions before the next one runs.

```
Facebook export  ─►  parse_raw_data.py  ─►  build_dataset.py  ─►  pii.py  ─►  train.jsonl
   254,546 msgs        251,167 clean         7,792 examples       scrubbed      6,906 / 886
```

| Stage | What it does | Result |
|---|---|---|
| `parse_raw_data.py` | Walk 238 threads, repair encoding, restore ordering, filter noise | 251,167 messages |
| `build_dataset.py` | Merge bursts, split sessions, build context/target pairs | 7,792 examples |
| `pii.py` | Redact patterns, pseudonymise 1,357 name tokens | 0 PII matches remaining |

**Encoding.** 47.8% of messages arrived mojibake-encoded. The parser asserts zero residual
`Ã`/`Å` sequences before writing.

**Structure.** 37,137 messages in 1:1 threads collapse to 17,631 turns once burst-typing is
merged — nearly half of all consecutive message pairs come from the same sender within 60
seconds. Those become 1,480 conversation sessions at a 4-hour gap threshold.

**Verification.** Both modules assert their invariants rather than trusting them: message
accounting balances, timestamps are monotonic within threads, no thread appears in both splits,
every example ends with my turn, and no PII pattern survives the scrub.

### What the exploratory analysis actually decided

Three of the numbers in `build_dataset.py` came from measurement, and two overturned the plan.

**Session threshold doesn't matter for data volume.** Widening it from 5 minutes to 24 hours —
a 288× change — moves the usable pair count by 6.7% (16,638 → 17,747). Almost all messages sit
mid-conversation, so only session-initial turns are affected. The threshold was chosen on
conversation coherence instead, by reading sessions at each candidate.

**Reply concentration is low.** It takes 19,192 distinct strings to cover half my output.
`xd`, my single most-used reply across three years, is 0.99% of my messages. Hence no downsampling.

**Burst-merging is where the structure is.** Same-sender gaps have a median of 7.5 seconds; a
60-second window captures 91% of burst-typed pairs, with clear diminishing returns beyond it.

---

## Key design decisions

| Decision | Choice | Rationale |
|---|---|---|
| Architecture | Decoder-only transformer (causal LM) | The task is conversational continuation, not sequence transduction. No encoder is needed. |
| Pretrain vs. fine-tune | Fine-tune | Dataset is ~4 orders of magnitude too small to pretrain. Stage 1 demonstrates this rather than assuming it. |
| Base model | Polish-native (Bielik family) | Polish tokenizes ~2× less efficiently than English under English-first tokenizers, wasting scarce context budget and degrading quality. |
| Adaptation method | QLoRA (4-bit NF4 + LoRA) | Only method that fits a useful model in 4 GB VRAM. Small checkpoints, low overfitting risk on a small dataset. |
| Loss masking | Assistant turns only | Training on the other participant's messages would teach the model to imitate them too, diluting the persona. |
| Train/val split | By thread, never random | Random splitting leaks near-duplicate contexts across the split and produces a meaninglessly optimistic validation loss. |
| Sequence length | Short (512 tokens) | VRAM ceiling, and Polish token inflation makes long contexts expensive. |
| v1 scope | 1:1 threads only | Group chats hold ~40k more pairs but need speaker-labelled context and represent a measurably different persona. Deferred to v2. |
| Short replies | Kept, not downsampled | Measured: top-20 strings are 5.0% of output. The standard mitigation would distort a distribution that isn't skewed. |
| Sampling temperature | 0.6, not 0.8 | Found empirically after training. At 0.8 the model produced fluent non-sequiturs; 0.6 restored multi-turn coherence without collapsing onto filler. |
| Deployment | Terminal REPL | Messenger deployment requires Meta app review; out of scope, and the data is private. |

---

## Evaluation

Because there is no accuracy metric, the model is assessed four ways:

1. **Validation perplexity** on entirely held-out conversation threads, base vs. fine-tuned — the
   one rigorous quantitative number.
2. **Style distribution matching** — generated replies vs. my real messages compared on message
   length, emoji rate, capitalisation and punctuation habits, and n-gram overlap. Answers "does it
   write like me" statistically rather than anecdotally.
3. **Blind discrimination test** — a friend is shown shuffled (real, generated) reply pairs and
   guesses which is mine. 50% accuracy is a perfect score.
4. **Memorisation audit** — what fraction of generated replies appear verbatim in training data.
   Separates learned style from regurgitation.

---

## Results

### Validation perplexity

Measured on 886 held-out examples from 18 threads the model never saw, with loss masked to
my turns only — the same masking used in training, so the two numbers are comparable.

| Model | Val loss | Perplexity |
|---|---|---|
| Bielik-1.5B-v3.0-Instruct, untuned | 3.640 | **38.1** |
| + QLoRA adapter (best checkpoint) | 2.890 | **18.0** |

Training ran 3 epochs (1,296 steps, 21 hours on the RTX 3050), but validation loss bottomed
out at **step 800 — epoch 1.85** — and rose steadily afterwards. That is the expected
small-data overfitting turn, and `load_best_model_at_end` keeps the checkpoint from the
minimum rather than the end of training.

```
step  100   eval_loss 3.071
step  400   eval_loss 2.892
step  800   eval_loss 2.890   <- best, kept
step 1296   eval_loss 3.014   <- overfitting
```

The adapter is 81 MB against a 3.2 GB base model, and trains 21.1M of 1.6B parameters (1.3%).

### A sample conversation

Fine-tuned model, temperature 0.6. Unedited.

```
you> hejka, co sądzisz o pink floyd?
bot> Oo
     Nie wiem czy już to wspominałem ale mam trochę ich albumów na dysku
     więc jakby mogę ci pożyczyć

you> fajnie, masz the wall? co sądzisz o tym albumie
bot> No mam xd
     The wall jest naprawdę spoko
     W sensie wsm każdy album Pink Floyd jest dobry
     Ale ten jest moim zdaniem najbardziej kultowy i ponadczasowy
     I wkurwia mnie trochę że wszyscy tak chwalą new life is beautiful
     a ja uważam że to jeden z najgorszych albumów jakie kiedykolwiek powstały xdd

you> idziesz dzisiaj na piwko?
bot> No ja jutro chyba nie bo muszę się uczyć

you> no ale dzisiaj dawaj pogramy coś na gitarkach
bot> A dobra może wbije do mnie

you> co lubisz grać na gitarze
bot> Lubię grać wszystko od klasyki po rock progresywny xd
     Chujowo mi idzie solówka xdd
     Ale próbuję się uczyc
```

For comparison, the **untuned** base model given the same opening:

```
you> siema, co tam?
bot> Cześć! Wszystko dobrze. Dziękuję za pytanie. Jak mogę Ci dzisiaj pomóc?
```

The difference is the whole result. The base model is a polite assistant with full
punctuation and an offer of help. The fine-tuned model burst-types across several messages,
drops diacritics (`uczyc`), swears casually, uses `xd`/`xdd` and `wsm`, and holds an opinion.

Note the failure mode too: **"new life is beautiful" is not a Pink Floyd album.** Fluent,
in-voice, and confidently wrong — see [Limitations](#limitations).

### Sampling temperature mattered more than expected

At the default temperature of 0.8 the model produced non-sequiturs — grammatically fine and
stylistically right, but not responsive to the question. At **0.6** it became coherent across
multiple turns, as above.

That is a symptom of genuine uncertainty rather than a bug: with perplexity 18 on
open-ended chat, the distribution over next tokens is flat, and high-temperature sampling
from a flat distribution is how you get a reply that ignores the question. Nothing was
retrained; only the sampling changed.

---

## Tech stack

`PyTorch` · `transformers` · `peft` · `trl` · `bitsandbytes` · `tokenizers` · `pandas` ·
`matplotlib` · `jupytext`

Trained on a single RTX 3050 Laptop GPU (4 GB VRAM). `black` and `pylint` run in CI on every push.

---

## Repository structure

```
messenger-bot/
├── src/
│   ├── parse_raw_data.py       # Export walker: encoding repair, ordering, noise filtering
│   ├── build_dataset.py        # Burst merging, sessionization, SFT example construction
│   ├── pii.py                  # Redaction and stable participant pseudonymization
│   ├── count_strings.py        # CLI for inspecting repeated strings, words and n-grams
│   ├── scratch/                # Stage 1 — transformer implemented from scratch
│   ├── finetune/               # Stage 2 — QLoRA training
│   └── chat.py                 # Terminal chat interface
├── notebooks/
│   ├── boring_reply_problem.py # Reply length and concentration analysis
│   └── conversation_gaps.py    # Burst-merge window and session threshold
├── eval/                       # Style metrics and evaluation
├── tests/
└── data/                       # Gitignored — never committed
```

Notebooks are [jupytext](https://jupytext.readthedocs.io)-paired: the `.py` is committed, the
`.ipynb` is not. Notebook JSON diffs are unreadable in review, and outputs would commit private
message text into git history.

---

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate

# Install torch matched to your CUDA version first
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python -c "import torch; print(torch.cuda.is_available())"
```

### Obtaining the data

Facebook → Settings & Privacy → Accounts Center → Your information and permissions →
**Download your information**. Select **Messages** only, format **JSON** (not HTML), media quality
**Low**. Meta takes hours to days to prepare the archive. Extract it into `data/raw/`.

JSON rather than HTML: the HTML export renders timestamps as localised strings that need
locale-aware parsing, and buries structure in obfuscated CSS classes that change between export
versions. JSON costs one line to fix the encoding and gives stable keys.

### Running the pipeline

```bash
python -m src.parse_raw_data --export data/raw/<export_dir> --out data/processed/messages.parquet
python -m src.build_dataset  --messages data/processed/messages.parquet --out-dir data/processed
python -m src.pii --in data/processed/train.jsonl --out data/processed/train.clean.jsonl
python -m src.pii --in data/processed/val.jsonl   --out data/processed/val.clean.jsonl
```

Each stage verifies its own output; `src/pii.py --audit <file>` re-scans a dataset and reports
any PII that survived.

### Note for Ubuntu users on a recent kernel

Ubuntu ships NVIDIA kernel modules as prebuilt per-kernel packages. If you upgrade to a kernel
newer than your driver branch supports, `nvidia-smi` fails even though the driver appears installed
— there is simply no module built for the running kernel. Check that a
`linux-modules-nvidia-<branch>-$(uname -r)` package exists for your driver branch, and move to a
newer branch if it doesn't. With Secure Boot enabled, prefer these distro-signed prebuilt modules
over DKMS, which requires manual MOK enrollment.

---

## Privacy and ethics

This project trains on private conversations involving people who did not consent to being part of
a machine learning dataset. That shapes how it is built:

- **The dataset never leaves my machine.** No cloud training, no hosted APIs, no uploads.
- **`data/` is gitignored** and no raw messages, checkpoints, or samples derived from real
  conversations are committed.
- **PII is scrubbed** — emails, phone numbers, bank accounts, national ID numbers, postal codes
  and street addresses are replaced with placeholders, and all 1,357 name tokens are mapped to
  stable pseudonyms. `src/pii.py --audit` verifies zero remaining matches.
- **Loss is computed on my messages only.** The model is not trained to reproduce anyone else.
- **Not deployed.** The bot is never given the ability to speak to real people as me.

Pseudonyms are drawn without replacement so two people never collapse into one, and the mapping is
seeded so the same person is the same pseudonym across every run. Names are collected from *every*
thread rather than only those in the dataset: someone who appears solely in a group chat can still
be mentioned inside a 1:1 conversation.

Any screenshots or samples published from this project are drawn from pseudonymised data.

---

## Limitations

- **It imitates style, not knowledge.** The model has no grounded facts about my life and will
  confidently invent them. In the sample conversation above it names a Pink Floyd album that
  does not exist, in fluent in-character Polish. This is inherent to the approach: the training
  signal is *how* I write, and nothing anywhere supplies *what is true*.
- **Coherence degrades outside familiar ground.** My conversations lean heavily on context that
  is not in the text — who someone is, what happened yesterday, what a photo showed. On topics
  with that structure the model produces stylistically perfect non-sequiturs. It holds together
  best on general subjects, like the music exchange above, where the conversation is
  self-contained.
- **7,792 examples is a small dataset**, even for LoRA. Overfitting is the default failure mode and
  the line between learning style and memorising replies is thin — hence the memorisation audit.
- **Single-persona, single-language.** Trained on Polish 1:1 conversations; behaviour outside that
  distribution is untested.
- **Pseudonymisation is imperfect.** Polish inflects names (`Kasia` → `Kasi`, `Kasię`, `Kasiu`), and
  the matcher uses a bounded suffix rule rather than a morphological analyser. Coverage is good, not
  total.
- **The export covers three years, not everything.** Meta applied a date-range limit to the archive,
  so this is a recent slice of my history rather than all of it.
- **Evaluation is partly subjective.** Perplexity is rigorous; "does this sound like me" is not.

## Future work

Group conversations with speaker conditioning · retrieval over message history for factual
grounding · preference optimisation (DPO) on my own ratings of generated replies · larger base
models via gradient accumulation or rented compute

---

## Licence

Code is MIT. The training data is private and not distributed.
