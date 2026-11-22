"""Unit tests for BPETokenizer."""

from pathlib import Path
from src.data.bpe_tokenizer import BPETokenizer


def test_bpe_tokenizer_training_and_roundtrip(tmp_path: Path):
    corpus = "low lower newest widest lowest neural network language model"
    tok = BPETokenizer.train(corpus, vocab_size=35, min_frequency=2)

    assert tok.vocab_size >= len(BPETokenizer.SPECIAL_TOKENS)
    assert len(tok.merges) > 0

    encoded = tok.encode("lowest neural model", add_special_tokens=True)
    assert encoded[0] == BPETokenizer.BOS_ID
    assert encoded[-1] == BPETokenizer.EOS_ID

    decoded = tok.decode(encoded, skip_special_tokens=True)
    assert "lowest" in decoded
    assert "neural" in decoded

    save_path = tmp_path / "bpe_tok.json"
    tok.save(save_path)
    assert save_path.exists()

    loaded_tok = BPETokenizer.load(save_path)
    assert loaded_tok.vocab_size == tok.vocab_size
    assert loaded_tok.merges == tok.merges
