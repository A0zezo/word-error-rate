"""Word and character error rates with an explicit edit breakdown.

WER is (substitutions + deletions + insertions) / reference length. The breakdown
matters as much as the number: a system that drops words and one that invents them
can show the same WER and need different fixes.
"""
from __future__ import annotations

import re
import string

_PUNCT = set(string.punctuation)


def normalize(text: str, lowercase: bool = True, strip_punctuation: bool = True) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if lowercase:
        text = text.lower()
    if strip_punctuation:
        text = "".join(ch for ch in text if ch not in _PUNCT)
    return " ".join(text.split())


def tokenize(text: str, **kwargs) -> list[str]:
    return normalize(text, **kwargs).split()


def edit_operations(reference, hypothesis):
    """Return (substitutions, deletions, insertions) turning reference into hypothesis."""
    ref = list(reference)
    hyp = list(hypothesis)
    n, m = len(ref), len(hyp)
    # dp[i][j] = cost of aligning ref[:i] with hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost,      # match or substitute
                           dp[i - 1][j] + 1,             # delete from reference
                           dp[i][j - 1] + 1)             # insert into hypothesis
    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins


def wer(reference, hypothesis, as_tokens: bool = False) -> float:
    """Word error rate. Accepts token lists, or strings when as_tokens is False."""
    ref = list(reference) if as_tokens else tokenize(reference)
    hyp = list(hypothesis) if as_tokens else tokenize(hypothesis)
    if not ref:
        raise ValueError("reference is empty, WER is undefined")
    subs, dels, ins = edit_operations(ref, hyp)
    return (subs + dels + ins) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate on normalised strings."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        raise ValueError("reference is empty, CER is undefined")
    subs, dels, ins = edit_operations(ref, hyp)
    return (subs + dels + ins) / len(ref)


def corpus_wer(pairs) -> dict:
    """Corpus WER weights by reference length; the mean of per-utterance WER does not.

    pairs: iterable of (reference, hypothesis) strings.
    """
    total_edits = total_ref = 0
    per_utterance = []
    subs = dels = ins = 0
    count = 0
    for reference, hypothesis in pairs:
        ref = tokenize(reference)
        hyp = tokenize(hypothesis)
        if not ref:
            continue
        s, d, i = edit_operations(ref, hyp)
        subs += s
        dels += d
        ins += i
        total_edits += s + d + i
        total_ref += len(ref)
        per_utterance.append((s + d + i) / len(ref))
        count += 1
    if total_ref == 0:
        raise ValueError("no non-empty references in the input")
    return {
        "utterances": count,
        "corpus_wer": total_edits / total_ref,
        "mean_utterance_wer": sum(per_utterance) / len(per_utterance),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "reference_tokens": total_ref,
    }
