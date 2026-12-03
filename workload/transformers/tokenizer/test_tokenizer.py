from pathlib import Path

import pytest

from _my_bpe import BPETokenizer


CORPUS = (
    "hello world! This tokenizer is trained from my own text. "
    "We build byte-pair merges and test encoding, decoding, and saving.\n"
) * 500


def test_import_alias_and_repr():
    tokenizer = BPETokenizer.train(CORPUS, vocab_size=300)
    assert "BPETokenizer" in repr(tokenizer)


def test_train_to_requested_vocabulary_size():
    tokenizer = BPETokenizer.train(CORPUS, vocab_size=300)
    assert tokenizer.n_vocab == 300
    assert tokenizer.vocab_size == 300
    assert len(tokenizer) == 300
    assert tokenizer.max_token_value == 299


def test_round_trip_ascii_unicode_and_unknown_to_training_corpus():
    tokenizer = BPETokenizer.train(CORPUS, vocab_size=320)
    text = "Hello, world! Καλημέρα 🌍 — こんにちは\nNew line and tabs:\t✓"
    token_ids = tokenizer.encode(text)
    assert tokenizer.decode(token_ids) == text
    assert tokenizer.decode_bytes(token_ids) == text.encode("utf-8")


def test_empty_text_and_empty_input():
    tokenizer = BPETokenizer.train("", vocab_size=256)
    assert tokenizer.n_vocab == 256
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_token_bytes_and_vocab_mapping():
    tokenizer = BPETokenizer.train(CORPUS, vocab_size=280)
    assert tokenizer.decode_single_token_bytes(65) == b"A"
    assert tokenizer.token_bytes(65) == b"A"
    ranks = tokenizer.mergeable_ranks
    assert ranks[b"A"] == 65
    assert ranks == tokenizer.get_vocab()
    assert tokenizer.special_tokens_set == set()


def test_batch_encoding():
    tokenizer = BPETokenizer.train(CORPUS, vocab_size=300)
    texts = ["hello", "world", "🌍"]
    encoded = tokenizer.encode_batch(texts)
    assert [tokenizer.decode(item) for item in encoded] == texts


def test_streaming_iterator_training():
    documents = ("repeated document with byte pair encoding " for _ in range(500))
    tokenizer = BPETokenizer.train_from_iterator(documents, vocab_size=290)
    assert tokenizer.n_vocab == 290
    sample = "repeated document with byte pair encoding"
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_train_from_file_reads_utf8(tmp_path: Path):
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(CORPUS, encoding="utf-8")
    tokenizer = BPETokenizer.train_from_file(str(corpus_path), vocab_size=300)
    assert tokenizer.n_vocab == 300
    assert tokenizer.decode(tokenizer.encode("hello world")) == "hello world"


def test_save_load_round_trip(tmp_path: Path):
    tokenizer = BPETokenizer.train(CORPUS, vocab_size=320)
    model_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(model_path))

    loaded = BPETokenizer.load(str(model_path))
    sample = "A saved tokenizer should behave exactly the same. 🚀"
    assert loaded.n_vocab == tokenizer.n_vocab
    assert loaded.merges == tokenizer.merges
    assert loaded.encode(sample) == tokenizer.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample


def test_rejects_vocab_smaller_than_byte_alphabet():
    with pytest.raises(ValueError, match="at least 256"):
        BPETokenizer.train("hello", vocab_size=255)


def test_rejects_zero_min_frequency():
    with pytest.raises(ValueError, match="min_frequency"):
        BPETokenizer.train("hello", vocab_size=300, min_frequency=0)


def test_rejects_unknown_token_id():
    tokenizer = BPETokenizer.train(CORPUS, vocab_size=280)
    with pytest.raises(ValueError, match="outside this vocabulary"):
        tokenizer.decode([tokenizer.n_vocab + 10])
