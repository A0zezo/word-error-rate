import pytest

from wer import cer, corpus_wer, edit_operations, normalize, tokenize, wer


def test_normalisation_and_tokenisation():
    assert normalize("Hello,  World!") == "hello world"
    assert normalize("Hello, World!", lowercase=False, strip_punctuation=False) == "Hello, World!"
    assert tokenize("A  b\nc.") == ["a", "b", "c"]


def test_perfect_transcript_has_zero_error():
    assert wer("the cat sat", "the cat sat") == 0.0
    assert cer("abc", "abc") == 0.0


def test_one_substitution():
    assert edit_operations(["the", "cat"], ["the", "dog"]) == (1, 0, 0)
    assert wer("the cat sat", "the dog sat") == pytest.approx(1 / 3)


def test_one_deletion_and_one_insertion():
    assert edit_operations(["a", "b", "c"], ["a", "c"]) == (0, 1, 0)
    assert edit_operations(["a", "c"], ["a", "b", "c"]) == (0, 0, 1)
    assert wer("a b c", "a c") == pytest.approx(1 / 3)
    assert wer("a c", "a b c") == pytest.approx(1 / 2)


def test_empty_hypothesis_is_all_deletions():
    assert edit_operations(["a", "b"], []) == (0, 2, 0)
    assert wer("a b", "") == 1.0


def test_cer_counts_characters():
    assert cer("abcd", "abxd") == pytest.approx(0.25)
    assert cer("abcd", "abcd!") == pytest.approx(0.0)      # punctuation stripped


def test_corpus_wer_weights_by_length():
    pairs = [("a b c d e f g h i j", "a b c d e f g h i j"),   # 0 errors, 10 tokens
             ("x y", "z w")]                                    # 2 errors, 2 tokens
    out = corpus_wer(pairs)
    assert out["corpus_wer"] == pytest.approx(2 / 12)
    assert out["mean_utterance_wer"] == pytest.approx(0.5)      # the unweighted mean is much worse
    assert out["substitutions"] == 2


def test_breakdown_totals_match_the_error_count():
    pairs = [("a b c", "a x c"), ("d e", "d e f"), ("g h", "g")]
    out = corpus_wer(pairs)
    assert out["substitutions"] == 1
    assert out["insertions"] == 1
    assert out["deletions"] == 1
    assert out["reference_tokens"] == 7
    assert out["corpus_wer"] == pytest.approx(3 / 7)


def test_alignment_handles_repeated_tokens():
    # a naive greedy matcher would mis-align this; the DP should not
    assert edit_operations(["a", "a", "b"], ["a", "b", "b"]) == (1, 0, 0)


def test_validation():
    with pytest.raises(ValueError):
        wer("", "anything")
    with pytest.raises(ValueError):
        cer("", "x")
    with pytest.raises(ValueError):
        corpus_wer([("", "")])
    with pytest.raises(TypeError):
        normalize(123)
