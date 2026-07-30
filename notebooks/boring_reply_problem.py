# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How bad is the boring reply problem in our data?
#
# Trained naively on chat history, a language model learns that the optimal response to
# anything is `ok`. Short filler replies are both the most frequent target and the least
# informative, so the model collapses onto them.
#
# This notebook quantifies the problem so that `build_dataset.py` can be configured with
# measured numbers rather than guesses. Three questions:
#
# 1. How long are my messages, in characters and in words?
# 2. What share of them are too short to be worth training on?
# 3. How concentrated is my vocabulary of replies — what fraction of everything I send is
#    accounted for by a handful of distinct strings?

# %%
# pylint: disable=missing-module-docstring,wrong-import-position
import os
import sys

# Jupyter puts notebooks/ on sys.path, not the repo root. Fix both the import
# path and the working directory so relative data paths resolve as they do in CLI scripts.
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

# %load_ext autoreload
# %autoreload 2

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.count_strings import DEFAULT_DATA, count_messages, load

# %% [markdown]
# ## Load my own messages
#
# `load(..., who="me")` filters to messages I sent. Attachment placeholders (`<photo>`,
# `<sticker>`, ...) are separated out: they are not text, and their fixed 7-character
# length would distort every distribution below. Their share is itself worth knowing.

# %%
mine = load(data_path=DEFAULT_DATA, path_filter=None, who="me")

attachments = mine[mine["is_attachment"]]
text = mine.loc[~mine["is_attachment"], "text"]

print(f"my messages       : {len(mine):,}")
print(f"  text            : {len(text):,}")
print(f"  attachments      : {len(attachments):,} ({len(attachments) / len(mine):.1%})")

# %% [markdown]
# ## 1. Length distributions
#
# One number per message, so this is a plain pandas operation — no `Counter` involved.
# `Counter` answers a different question ("how often does this exact string repeat?"),
# which is what section 3 uses it for.

# %%
chars = text.str.len()
words = text.str.split().str.len()

summary = pd.DataFrame(
    {
        "characters": chars.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.99]),
        "words": words.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.99]),
    }
)
summary.round(1)

# %% [markdown]
# Both distributions are heavily right-skewed: a large mass of very short messages and a
# long thin tail. A log y-axis is necessary to see the tail at all, and the x-axis is
# clipped because a handful of extreme outliers would otherwise flatten everything.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].hist(chars.clip(upper=150), bins=75, color="#4c72b0")
axes[0].set(
    xlabel="characters per message",
    ylabel="messages (log)",
    title="Length in characters",
)
axes[0].axvline(
    chars.median(), color="#c44e52", ls="--", label=f"median = {chars.median():.0f}"
)

axes[1].hist(words.clip(upper=40), bins=40, color="#55a868")
axes[1].set(
    xlabel="words per message", ylabel="messages (log)", title="Length in words"
)
axes[1].axvline(
    words.median(), color="#c44e52", ls="--", label=f"median = {words.median():.0f}"
)

for ax in axes:
    ax.set_yscale("log")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle("My message lengths (x-axis clipped, y-axis log)", y=1.02)
fig.tight_layout()

# %% [markdown]
# ## 2. How much of my output is too short to train on?
#
# The cumulative share at each cutoff. This is the number that sets the downsampling
# threshold: everything at or below the chosen length is filler that would otherwise
# dominate the training targets.

# %%
cutoffs = pd.DataFrame(
    [
        {
            "max_chars": n,
            "messages": int((chars <= n).sum()),
            "share": (chars <= n).mean(),
        }
        for n in (1, 2, 3, 4, 5, 10, 15, 20)
    ]
)
cutoffs["share"] = cutoffs["share"].map(lambda share: f"{share:.1%}")
cutoffs  # pylint: disable=pointless-statement

# %%
one_word = (words == 1).mean()
print(f"single-word messages : {one_word:.1%}")
print(f"<= 3 characters      : {(chars <= 3).mean():.1%}")
print(f"<= 5 characters      : {(chars <= 5).mean():.1%}")

# %% [markdown]
# ## 3. How concentrated are my replies?
#
# **This** is what `Counter` is for: counting how often each *distinct* string appears.
# `count_messages` returns a `Counter` mapping message text to its number of occurrences,
# so `.most_common()` ranks my repeated replies and a cumulative sum over those counts
# shows how much of my total output a small number of strings accounts for.

# %%
counts = count_messages(texts=text, lowercase=True, min_len=1)
ranked = counts.most_common()
total = sum(counts.values())

print(f"{total:,} messages, {len(counts):,} distinct strings\n")
for rank, (value, count) in enumerate(ranked[:15], start=1):
    print(f"{rank:>3}. {count:>6,}  {count / total:5.2%}  {value[:50]}")

# %%
cumulative = np.cumsum([count for _, count in ranked]) / total

for n in (10, 20, 50, 100, 500):
    print(f"top {n:>4} distinct strings = {cumulative[n - 1]:.1%} of everything I send")

# %%
fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(range(1, len(cumulative) + 1), cumulative * 100, color="#4c72b0")
ax.set(
    xscale="log",
    xlabel="number of distinct strings (log)",
    ylabel="cumulative share of my messages (%)",
    title="Reply concentration",
    ylim=(0, 100),
)
ax.axhline(50, color="#c44e52", ls="--", lw=1)
# How few distinct strings it takes to cover half of everything I send.
half = int(np.searchsorted(cumulative, 0.5) + 1)
ax.annotate(
    f"{half:,} strings cover 50%",
    xy=(half, 50),
    xytext=(half * 1.5, 35),
    arrowprops={"arrowstyle": "->", "color": "#c44e52"},
    color="#c44e52",
)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

# %% [markdown]
# ## Numbers for `build_dataset.py`
#
# Fill these in from the output above; they become the filtering constants in the next module.
#
# | Quantity | Value | Use |
# |---|---|---|
# | Median length (chars / words) | | Sanity check on `seq_len` |
# | Share <= 3 chars | | Downsampling threshold candidate |
# | Share single-word | | Ditto |
# | Top-20 share | | How aggressively filler must be reduced |
# | Attachment share | | Whether `<photo>` tokens are worth keeping |
#
# The decision is *not* to delete short replies — they are a genuine feature of how I
# write, and removing them entirely would make the model unnaturally verbose. The goal is
# to downsample them to roughly 20-30% of their natural rate, so they remain represented
# without dominating the targets.
