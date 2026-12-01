"""Qwen BPE with the additional CJK isolation used by MAGI-2 Preview."""
import re
import unicodedata

import regex

from hftrainer.models.minimax_h3.network.tokenizer import (
    _BYTE_ENCODER, MiniMaxH3Tokenizer,
)


# The reference passes its CJK pattern to Oniguruma. Its final uppercase
# escape is interpreted as the ASCII range 0..U, including letters and
# punctuation. Preserve the released behavior, including inside English text.
_ISOLATED = re.compile(r"([0-U\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC])")
_QWEN_PIECES = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class Magi2PreviewTokenizer(MiniMaxH3Tokenizer):
    def tokenize_with_spans(self, text):
        text = unicodedata.normalize("NFC", str(text))
        cursor = 0
        for is_special, chunk in self._split_special(text):
            chunk_bytes = len(chunk.encode("utf-8"))
            if is_special:
                yield chunk, (cursor, cursor + chunk_bytes)
                cursor += chunk_bytes
                continue
            for segment in filter(None, _ISOLATED.split(chunk)):
                for piece in _QWEN_PIECES.findall(segment):
                    byte_piece = "".join(_BYTE_ENCODER[value] for value in piece.encode("utf-8"))
                    for token in self._merge_bpe(byte_piece):
                        yield token, (cursor, cursor + len(token))
                        cursor += len(token)

    def tokenize(self, text):
        return [token for token, _ in self.tokenize_with_spans(text)]

    def figure_indices(self, text, marker="<Figure 1>"):
        text = unicodedata.normalize("NFC", text)
        index = text.find(marker)
        if index < 0:
            return []
        start = len(text[:index].encode("utf-8"))
        end = start + len(marker.encode("utf-8"))
        shift = int(self.add_bos_token and self.bos_token_id is not None)
        return [
            index + shift
            for index, (_, (left, right)) in enumerate(self.tokenize_with_spans(text))
            if left < end and right > start
        ]
