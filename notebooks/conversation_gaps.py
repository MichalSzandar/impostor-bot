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
# # Where does one conversation end and the next begin?
#
# There is no ground truth for "a turn" or "a conversation" in a chat log. People send four
# messages in a row while composing one thought, and reply to each other three days later.
# Both of those have to be handled before the data can become training examples, and both
# are decisions made here rather than derived from the data.
#
# Two thresholds come out of this notebook:
#
# 1. **Burst-merge window** — gap below which consecutive messages *from the same sender*
#    are one turn rather than two.
# 2. **Session gap** — gap above which a reply is a new conversation rather than a response
#    to what came before.
#
# The plan guessed 60 seconds and 4 hours. This measures them instead.

# %%
# pylint: disable=missing-module-docstring,wrong-import-position
import os
import sys

if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

# %load_ext autoreload
# %autoreload 2

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.count_strings import DEFAULT_DATA, load

# %% [markdown]
# ## Compute the gap between every pair of consecutive messages
#
# Unlike the previous notebook this needs *everyone's* messages, not just mine — a gap is a
# property of the conversation, not of one speaker. Gaps are computed within each thread, so
# the first message of a thread has no gap and is dropped.

# %%
df = load(data_path=DEFAULT_DATA, path_filter=None, who="all")
df = df.sort_values(["thread_id", "timestamp_ms"]).reset_index(drop=True)

grouped = df.groupby("thread_id", sort=False)
df["gap_s"] = grouped["timestamp_ms"].diff() / 1000
# NaN for the first message of each thread, which is exactly where a session must start.
df["same_sender"] = df["sender"].eq(grouped["sender"].shift())

gaps = df.dropna(subset=["gap_s"])
same = gaps.loc[gaps["same_sender"], "gap_s"]
switch = gaps.loc[~gaps["same_sender"], "gap_s"]

print(f"consecutive pairs : {len(gaps):,}")
print(f"  same sender     : {len(same):,} ({len(same) / len(gaps):.1%})")
print(f"  speaker changed : {len(switch):,} ({len(switch) / len(gaps):.1%})")

# %% [markdown]
# ## The two distributions
#
# Log x-axis is essential: these gaps span seconds to months, and on a linear axis the entire
# structure collapses into the first pixel. Gaps are clipped at 1 second so that simultaneous
# messages do not fall off the log scale.

# %%
MINUTE, HOUR, DAY = 60, 3600, 86400
bins = np.logspace(0, np.log10(max(same.max(), switch.max())), 90)

fig, ax = plt.subplots(figsize=(12, 5))

ax.hist(
    same.clip(lower=1),
    bins=bins,
    alpha=0.65,
    label="same sender (burst typing)",
    color="#55a868",
)
ax.hist(
    switch.clip(lower=1),
    bins=bins,
    alpha=0.65,
    label="speaker changed (a reply)",
    color="#4c72b0",
)

for seconds, name in [(MINUTE, "1 min"), (HOUR, "1 hour"), (DAY, "1 day")]:
    ax.axvline(seconds, color="grey", ls=":", lw=1)
    ax.text(seconds, ax.get_ylim()[1] * 0.9, f" {name}", color="grey", fontsize=9)

ax.set(
    xscale="log",
    xlabel="gap between consecutive messages (seconds, log)",
    ylabel="number of message pairs",
    title="How long between messages?",
)
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

# %% [markdown]
# ## 1. Burst-merge window
#
# Same-sender gaps should be sharply concentrated at a few seconds: that is one thought being
# typed across several messages. The percentile where the distribution starts to flatten is
# where "still typing" ends and "sent something new" begins.

# %%
print("same-sender gap percentiles (seconds):")
print(same.quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(1).to_string())
print()
for window in (15, 30, 60, 120, 300):
    print(
        f"  merge window {window:>4}s -> merges {(same <= window).mean():.1%} of same-sender pairs"
    )

# %% [markdown]
# ## 2. Session gap
#
# The decision criterion is not really the shape of the histogram — it is how many usable
# training examples each threshold produces. A short threshold cuts conversations into
# fragments with no context; a long one glues unrelated conversations together.
#
# For each candidate, this counts the messages of mine that have at least one preceding
# message inside the same session, which is an upper bound on the SFT pairs available.


# %%
def session_stats(frame: pd.DataFrame, threshold_s: float) -> dict:
    """Split into sessions at gaps above the threshold and measure what comes out."""
    starts_session = frame["gap_s"].isna() | (frame["gap_s"] > threshold_s)
    session_id = starts_session.cumsum()
    position = frame.groupby(session_id).cumcount()

    return {
        "threshold": threshold_s,
        "sessions": int(starts_session.sum()),
        "median_len": float(frame.groupby(session_id).size().median()),
        "my_pairs": int((frame["is_me"] & (position > 0)).sum()),
    }


CANDIDATES = [
    5 * MINUTE,
    15 * MINUTE,
    30 * MINUTE,
    HOUR,
    2 * HOUR,
    4 * HOUR,
    8 * HOUR,
    DAY,
]

one_to_one = df[df["thread_type"] == "Regular"].reset_index(drop=True)

table = pd.DataFrame([session_stats(one_to_one, t) for t in CANDIDATES])
table["threshold"] = table["threshold"].map(
    lambda s: f"{s // 60} min" if s < HOUR else f"{s // 3600} h"
)
table.rename(
    columns={
        "sessions": "sessions",
        "median_len": "median msgs/session",
        "my_pairs": "my messages with context",
    }
)

# %% [markdown]
# Same thing for group threads, which have different dynamics — more participants means
# shorter gaps between messages and conversations that never really stop.

# %%
groups = df[df["thread_type"] == "RegularGroup"].reset_index(drop=True)
pd.DataFrame([session_stats(groups, t) for t in CANDIDATES])

# %% [markdown]
# ## Does the threshold actually change how much data I get?
#
# The natural assumption is that this is a trade-off: a longer threshold keeps more context
# and yields more usable pairs. Worth checking whether that is true here before treating it
# as a difficult decision.

# %%
fine = list(range(MINUTE, 12 * HOUR, 10 * MINUTE))
curve = pd.DataFrame([session_stats(one_to_one, t) for t in fine])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(curve["threshold"] / HOUR, curve["my_pairs"], color="#4c72b0")
axes[0].set(
    xlabel="session gap threshold (hours)",
    ylabel="my messages with usable context",
    title="Training pairs available",
)
# Start the axis at zero: on a zoomed axis a 1% change looks like a dramatic curve.
axes[0].set_ylim(0, curve["my_pairs"].max() * 1.1)

axes[1].plot(curve["threshold"] / HOUR, curve["median_len"], color="#55a868")
axes[1].set(
    xlabel="session gap threshold (hours)",
    ylabel="median messages per session",
    title="Session length",
)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
fig.tight_layout()

# %% [markdown]
# If the pair count is close to flat, then data volume does not constrain this choice at all,
# and the threshold has to be picked on **coherence** grounds instead: does a session read as
# one conversation, or as two unrelated ones stuck together?
#
# That question is answered by reading sessions, not by plotting. The cell below prints a few
# so the threshold can be judged directly. Output stays local — do not commit it.


# %%
def show_session(
    frame: pd.DataFrame, threshold_s: float, index: int, max_rows: int = 25
) -> None:
    """Print one session so its coherence can be judged by eye."""
    starts = frame["gap_s"].isna() | (frame["gap_s"] > threshold_s)
    session_id = starts.cumsum()
    session = frame[session_id == session_id.unique()[index]]

    print(
        f"--- session {index}, threshold {threshold_s / HOUR:g}h, {len(session)} messages ---"
    )
    for row in session.head(max_rows).itertuples():
        gap = "" if pd.isna(row.gap_s) else f"(+{row.gap_s / 60:.0f}m)"
        who = "ME " if row.is_me else "   "
        print(f"{who}{gap:>9}  {row.text[:70]}")


show_session(one_to_one, 4 * HOUR, index=40)

# %% [markdown]
# ## Numbers for `build_dataset.py`
#
# | Constant | Value | Source |
# |---|---|---|
# | `BURST_MERGE_WINDOW_S` | | Percentile table in section 1 |
# | `SESSION_GAP_S` | | Coherence of the printed sessions |
# | Expected 1:1 SFT pairs | | Pair count at the chosen threshold |
# | Expected group SFT pairs | | Same, group table |
#
# The pair counts decide EDA question 4: whether v1 can be built from 1:1 threads alone or
# whether group conversations have to be included to have enough data to train on.
