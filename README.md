# word-error-rate

Word and character error rates from a Levenshtein alignment, with the substitution, deletion and
insertion counts reported separately, and corpus WER computed the way it should be: total edits
over total reference tokens, not the average of per-utterance rates.

## Layout

```
wer/metrics.py      normalize, tokenize, edit_operations, wer, cer, corpus_wer
tests/test_metrics.py 10 tests: substitutions, deletions, insertions, repeated tokens, empty input
demo.py             the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
  noise  utterances  corpus WER  mean utt WER    sub    del    ins
   0.05          60       0.048         0.044     29     17     12
   0.10          60       0.106         0.110     50     45     44
   0.20          60       0.197         0.193    114     84     61

why the two averages differ: short utterances dominate the unweighted mean
  one perfect 10-token utterance and one 2-token utterance with 1 deletion
  corpus WER 0.083, mean utterance WER 0.250

normalisation changes the number, so state which one you report
  raw whitespace tokens: WER 0.750 (three tokens differ only by case or punctuation)
  normalised:            WER 0.000 ('the system model output' vs 'the system model output')

character error rate on the same pair
  CER 0.000
```

`python -m pytest -q`:

```
10 passed in 0.01s
```

## What the numbers say

- Injected noise of 5, 10 and 20 percent comes back as corpus WER of 0.048, 0.106 and 0.197. The
  alignment recovers the injected rate closely, which is a sanity check on the edit counting.
- Corpus WER and the mean of per-utterance WER diverge when utterance lengths vary: a perfect
  10-token line plus a 2-token line with one deletion gives corpus WER 0.083 and mean utterance WER
  0.250. Report which one you mean.
- Normalisation is worth 0.75 WER on a short pair: whitespace tokens keep case and punctuation, so
  "The System, model output!" against "the system model output" scores 0.750, while the normalised
  strings score 0.000. Speech pipelines usually normalise first and say so.
- The alignment handles repeated tokens correctly, which a greedy matcher gets wrong.

## Limits

- Pure Levenshtein on tokens. No optional weights per error type, no keyword or named-entity
  scoring, no alignment export, no confidence scores.
- `edit_operations` is O(n*m) in memory. Fine for sentences, wrong for long documents.
- Normalisation is deliberately minimal: lowercase and strip ASCII punctuation. Numbers, filler
  words and spelling variants are left alone.
- The demo uses synthetic corruption, not real ASR output, so the numbers describe the metric, not
  any recogniser.
