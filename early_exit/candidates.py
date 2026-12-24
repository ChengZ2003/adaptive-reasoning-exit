"""Online cue detection on complete, observed token boundaries."""
from dataclasses import dataclass
import re

from .config import CUES


@dataclass
class CandidatePosition:
    candidate_id: int
    token_index: int
    char_start: int
    char_end: int
    cue: str
    kind: str


def _chunks(text, tokenizer, token_ids):
    if token_ids is None:  # Text-only fixtures
        for match in re.finditer(r"\n[ \t]*\n|[^\s]+|[^\S\n]+|\n", text):
            yield match.group()
        return
    from tokenizers.decoders import DecodeStream

    stream = DecodeStream(skip_special_tokens=False)
    for token_id in token_ids:
        yield stream.step(tokenizer.backend_tokenizer, token_id) or ""


def find_candidates(text, tokenizer=None, cues=CUES, min_gap_tokens=96, max_candidates=5,
                    token_ids=None, min_start_tokens=0, earliest_tokens=()):
    """Use only the current decoded chunk and bounded left context.

    The token containing the end of a cue is included in full, even if it also
    contains punctuation. Never consult the next token to check a word boundary.
    """
    patterns = [re.escape(c) for c in cues if c]
    pattern = re.compile(r"\n[ \t]*\n" + (r"|(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)"
                                         if patterns else ""), re.I)
    window = max(64, max(map(len, cues), default=0) + 1)
    selected = []
    tail, offset, last = "", 0, 0
    for t, chunk in enumerate(_chunks(text, tokenizer, token_ids), 1):
        if len(selected) >= max_candidates:
            break
        if not chunk:
            continue
        observed = tail + chunk
        slot = len(selected)
        start = earliest_tokens[slot] if slot < len(earliest_tokens) else 0
        if t >= max(min_start_tokens, start) and (not selected or t - last >= min_gap_tokens):
            for match in pattern.finditer(observed, max(0, len(tail) - window)):
                if match.end() <= len(tail):
                    continue
                cue = match.group()
                char_end = offset + len(chunk)
                if token_ids is not None:
                    prefix = tokenizer.decode(token_ids[:t], skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
                    if prefix != text[:char_end]:
                        raise ValueError("Stream and token prefix do not agree")
                selected.append(CandidatePosition(slot, t, offset - len(tail) + match.start(),
                                                  char_end, cue, "paragraph" if "\n" in cue else "cue"))
                last = t
                break
        offset += len(chunk)
        tail = observed[-window:]
    return selected
