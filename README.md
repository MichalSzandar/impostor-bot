# Messenger Persona Bot

**Fine-tuning a language model on my own Facebook Messenger history to build a chatbot that talks like me — in Polish.**

> **Status: 🚧 In active development.** The data pipeline and training code are being built.
> Results below will be filled in as each stage completes.

---

## Overview

Roughly a decade of my Facebook Messenger conversations, exported and turned into a supervised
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

**The most common label is nothing.** My highest-frequency replies are `ok`, `xd`, `no`, `spoko`.
Trained naively, the model learns that the optimal response to anything is `ok`. Fixing this means
deliberately reshaping the target distribution without erasing a genuine feature of how I write.

**The dataset is four orders of magnitude too small to pretrain on.** A lifetime of chat is a few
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

<!-- Replace this section as each stage completes. Include the loss curves and the style plots. -->

*Pending — this section will report Stage 1 loss curves, Stage 2 base-vs-fine-tuned perplexity,
the style distribution comparison, and the blind test result.*

---

## Tech stack

`PyTorch` · `transformers` · `peft` · `trl` · `bitsandbytes` · `tokenizers` · `pandas` ·
`matplotlib`

Trained on a single RTX 3050 Laptop GPU (4 GB VRAM).

---

## Repository structure

```
messenger-bot/
├── src/
│   ├── parse_raw_data.py   # Export walker: encoding repair, ordering, filtering → tidy table
|   ├── count_strings.py    # Helper  script - lists most repeated words in a specific chat
│   ├── build_dataset.py    # Turn merging, sessionization, SFT pair construction
│   ├── pii.py              # PII scrubbing and participant pseudonymization
│   ├── scratch/            # Stage 1 — transformer implemented from scratch
│   ├── finetune/           # Stage 2 — QLoRA training
│   └── chat.py             # Terminal chat interface
├── notebooks/              # Exploratory analysis of the chat corpus
├── eval/                   # Style metrics and evaluation
├── tests/
└── data/                   # Gitignored — never committed
```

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
- **PII is scrubbed** — phone numbers, email addresses, bank account numbers, addresses — and other
  participants are replaced with stable pseudonyms before training.
- **Loss is computed on my messages only.** The model is not trained to reproduce anyone else.
- **Not deployed.** The bot is never given the ability to speak to real people as me.

Any screenshots or samples published from this project are drawn from pseudonymised data.

---

## Limitations

- **It imitates style, not knowledge.** The model has no grounded facts about my life and will
  confidently invent them. This is inherent to the approach, not a bug to be fixed.
- **Small-data overfitting is the default failure mode.** With a dataset this size the line between
  learning style and memorising replies is thin, which is why the memorisation audit exists.
- **Single-persona, single-language.** Trained on Polish 1:1 conversations; behaviour outside that
  distribution is untested.
- **Evaluation is partly subjective.** Perplexity is rigorous; "does this sound like me" is not.

## Future work

Group conversations with speaker conditioning · retrieval over message history for factual
grounding · preference optimisation (DPO) on my own ratings of generated replies · larger base
models via gradient accumulation or rented compute

---

## Licence

Code is MIT. The training data is private and not distributed.
