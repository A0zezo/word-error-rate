"""Corpus WER against the mean of per-utterance WER, and where the errors are."""
import numpy as np

from wer import cer, corpus_wer, normalize, wer

rng = np.random.default_rng(0)
VOCAB = ("the a system model output data training pipeline error value result "
         "user query context token vector index batch stream log metric test").split()


def sentence(n_words):
    return [VOCAB[i] for i in rng.integers(0, len(VOCAB), size=n_words)]


def corrupt(tokens, rate):
    out = []
    for token in tokens:
        roll = rng.random()
        if roll < rate / 3:
            out.append(VOCAB[rng.integers(0, len(VOCAB))])
        elif roll < 2 * rate / 3:
            continue
        else:
            out.append(token)
            if roll < rate:
                out.append(VOCAB[rng.integers(0, len(VOCAB))])
    return out


print(f"{'noise':>7}{'utterances':>12}{'corpus WER':>12}{'mean utt WER':>14}"
      f"{'sub':>7}{'del':>7}{'ins':>7}")
for rate in (0.05, 0.10, 0.20):
    pairs = []
    for _ in range(60):
        ref = sentence(int(rng.integers(4, 40)))
        pairs.append((" ".join(ref), " ".join(corrupt(ref, rate))))
    out = corpus_wer(pairs)
    print(f"{rate:>7.2f}{out['utterances']:>12}{out['corpus_wer']:>12.3f}"
          f"{out['mean_utterance_wer']:>14.3f}{out['substitutions']:>7}"
          f"{out['deletions']:>7}{out['insertions']:>7}")

print()
print("why the two averages differ: short utterances dominate the unweighted mean")
pairs = [("the system model output data training pipeline error value result",
          "the system model output data training pipeline error value result"),
         ("model output", "model")]
out = corpus_wer(pairs)
print("  one perfect 10-token utterance and one 2-token utterance with 1 deletion")
print(f"  corpus WER {out['corpus_wer']:.3f}, mean utterance WER {out['mean_utterance_wer']:.3f}")

print()
print("normalisation changes the number, so state which one you report")
ref = "The System, model output!"
hyp = "the system model output"
raw = wer(ref.split(), hyp.split(), as_tokens=True)      # whitespace tokens, case and punctuation kept
clean = wer(ref, hyp)                                    # lowercased, punctuation stripped
print(f"  raw whitespace tokens: WER {raw:.3f} (three tokens differ only by case or punctuation)")
print(f"  normalised:            WER {clean:.3f} ({normalize(ref)!r} vs {normalize(hyp)!r})")

print()
print("character error rate on the same pair")
print(f"  CER {cer(ref, hyp):.3f}")
