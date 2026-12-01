"""Local byte-level BPE with serialized isolated regex splits."""

from __future__ import annotations

import re
from typing import Iterable

import regex

from hftrainer.tokenization import LocalTokenizer, _BYTE_DECODER, _BYTE_ENCODER


class RegexByteTokenizer(LocalTokenizer):
    """Preserve literal added tokens and execute each serialized split in order."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        raw = self._raw_tokenizer
        components = raw["pre_tokenizer"]["pretokenizers"]
        self._splits = []
        for component in components[:-1]:
            self._splits.append(regex.compile(component["pattern"]["Regex"]))

        added = raw["added_tokens"]
        if any(entry[flag] for entry in added for flag in ("single_word", "lstrip", "rstrip")):
            raise ValueError("Unsupported DeepSeek added-token flags")
        self._added_contents = {entry["content"] for entry in added}
        all_literals = self._special_tokens | self._added_contents
        self._special_pattern = re.compile(
            "|".join(re.escape(token) for token in sorted(all_literals, key=lambda token: (-len(token), token)))
        )

    def _bpe_tokens(self, text: str):
        pieces = [text]
        for split in self._splits:
            split_pieces = []
            for piece in pieces:
                start = 0
                for match in split.finditer(piece):
                    if start < match.start():
                        split_pieces.append(piece[start:match.start()])
                    split_pieces.append(match.group())
                    start = match.end()
                if start < len(piece):
                    split_pieces.append(piece[start:])
            pieces = split_pieces
        output = []
        for piece in pieces:
            byte_pieces = [_BYTE_ENCODER[byte] for byte in piece.encode("utf-8")]
            output.extend(self._merge_bpe(byte_pieces))
        return output

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = False):
        buffer = bytearray()
        decoded = []
        for token_id in token_ids:
            token = self.id_to_token[int(token_id)]
            if skip_special_tokens and token in self._special_tokens:
                continue
            if token in self._added_contents:
                if buffer:
                    decoded.append(buffer.decode("utf-8", errors="replace"))
                    buffer.clear()
                decoded.append(token)
            else:
                buffer.extend(_BYTE_DECODER[char] for char in token)
        if buffer:
            decoded.append(buffer.decode("utf-8", errors="replace"))
        return "".join(decoded)
