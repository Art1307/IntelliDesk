"""Byte-Pair Encoding (BPE) subword tokenizer for IntelliDesk.

Offline, self-contained subword tokenizer that learns frequency-based byte-pair merges
while preserving special tokens (<pad>, <unk>, <bos>, <eos>).
"""

from __future__ import annotations

import json
from pathlib import Path
from collections import Counter
import torch


class BPETokenizer:
    """Subword BPE Tokenizer supporting offline training, encoding, and decoding."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

    def __init__(
        self,
        token_to_id: dict[str, int] | None = None,
        merges: list[tuple[str, str]] | None = None,
    ):
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.merges: list[tuple[str, str]] = list(merges) if merges else []

        # Initialize special tokens
        for idx, token in enumerate(self.SPECIAL_TOKENS):
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

        if token_to_id:
            for tok, idx in token_to_id.items():
                self.token_to_id[tok] = idx
                self.id_to_token[idx] = tok

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 256,
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        """Train BPE merges on text corpus until reaching target vocab_size."""
        instance = cls()

        # Step 1: Base vocabulary of unique individual characters
        unique_chars = sorted(set(text))
        curr_id = len(cls.SPECIAL_TOKENS)
        for ch in unique_chars:
            if ch not in instance.token_to_id:
                instance.token_to_id[ch] = curr_id
                instance.id_to_token[curr_id] = ch
                curr_id += 1

        # Words represented as lists of characters
        words = [list(w) for w in text.split(" ") if w]
        merges: list[tuple[str, str]] = []

        while len(instance.token_to_id) < vocab_size:
            # Count adjacent pair frequencies
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word in words:
                for i in range(len(word) - 1):
                    pair = (word[i], word[i + 1])
                    pair_counts[pair] += 1

            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < min_frequency:
                break

            merged_token = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            instance.token_to_id[merged_token] = curr_id
            instance.id_to_token[curr_id] = merged_token
            curr_id += 1

            # Update words with new merged token
            new_words = []
            for word in words:
                i = 0
                new_word = []
                while i < len(word):
                    if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                        new_word.append(merged_token)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_words.append(new_word)
            words = new_words

        instance.merges = merges
        return instance

    def encode_word(self, word: str) -> list[str]:
        """Apply learned BPE merges sequentially to a single word."""
        pieces = list(word)
        for pair in self.merges:
            if len(pieces) < 2:
                break
            i = 0
            new_pieces = []
            while i < len(pieces):
                if i < len(pieces) - 1 and (pieces[i], pieces[i + 1]) == pair:
                    new_pieces.append(pair[0] + pair[1])
                    i += 2
                else:
                    new_pieces.append(pieces[i])
                    i += 1
            pieces = new_pieces
        return pieces

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode text to token ID sequence."""
        tokens: list[int] = []
        if add_special_tokens:
            tokens.append(self.BOS_ID)

        words = text.split(" ")
        for w_idx, word in enumerate(words):
            if w_idx > 0:
                # Add space representation
                tokens.append(self.token_to_id.get(" ", self.UNK_ID))
            subwords = self.encode_word(word)
            for sub in subwords:
                tokens.append(self.token_to_id.get(sub, self.UNK_ID))

        if add_special_tokens:
            tokens.append(self.EOS_ID)

        return tokens

    def decode(
        self, tokens: list[int] | torch.Tensor, skip_special_tokens: bool = True
    ) -> str:
        """Decode token IDs back to human-readable string."""
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()

        result_pieces = []
        for tid in tokens:
            token = self.id_to_token.get(tid, self.UNK_TOKEN)
            if skip_special_tokens and token in self.SPECIAL_TOKENS:
                continue
            result_pieces.append(token)

        return "".join(result_pieces)

    def save(self, filepath: str | Path) -> None:
        """Save BPE vocabulary and merge rules to JSON."""
        data = {
            "type": "bpe",
            "token_to_id": self.token_to_id,
            "merges": self.merges,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str | Path) -> "BPETokenizer":
        """Load BPE tokenizer from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        merges = [tuple(m) for m in data.get("merges", [])]
        return cls(token_to_id=data.get("token_to_id"), merges=merges)
