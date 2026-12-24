"""Locate natural reasoning cues and map them to generated-token prefixes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Iterable, Optional, Union, List, Dict


@dataclass
class CandidatePosition:
    candidate_id: int
    token_index: int  # one-based generated prefix length, including the cue
    char_start: int
    char_end: int
    cue: str
    kind: str
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _token_count_at(text: str, char_end: int, tokenizer: Any = None, token_ids: Optional[List[int]] = None) -> int:
    prefix = text[:char_end]
    if tokenizer is not None and token_ids:
        # Decode generated prefixes from the exact IDs used by generation. This
        # avoids a silent BPE re-tokenization shift at whitespace/cue boundaries.
        try:
            for count in range(1, len(token_ids) + 1):
                decoded = tokenizer.decode(token_ids[:count], skip_special_tokens=True)
                if len(decoded) >= len(prefix):
                    return count
        except Exception:
            pass
    if tokenizer is not None:
        try:
            encoded = tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
            offsets = encoded.get("offset_mapping")
            if offsets:
                return max(1, sum(1 for start, end in offsets if end <= char_end and end > start))
            ids = encoded["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return max(1, len(ids))
        except Exception:
            try:
                ids = tokenizer.encode(prefix, add_special_tokens=False)
                return max(1, len(ids))
            except Exception:
                pass
    # This fallback is deterministic and deliberately conservative for fixtures.
    return max(1, len(re.findall(r"\S+", prefix)))


def find_candidates(
    text: str,
    tokenizer: Any = None,
    cues: Optional[Iterable[str]] = None,
    min_gap_tokens: int = 96,
    max_candidates: int = 5,
    token_ids: Optional[List[int]] = None,
) -> list[CandidatePosition]:
    cues = list(cues or ["hmm", "wait", "alternatively", "let's check", "let us check", "therefore", "thus", "so"])
    events: list[tuple[int, int, str, str]] = []
    lowered = text.lower()
    for cue in cues:
        pattern = re.escape(cue.lower())
        # Word boundaries avoid matching the "so" in unrelated words.
        regex = re.compile(rf"(?<!\w){pattern}(?!\w)", re.I)
        for match in regex.finditer(lowered):
            events.append((match.start(), match.end(), cue, "cue"))
    # A paragraph boundary is an observable point even when no cue was emitted.
    for match in re.finditer(r"\n\s*\n+", text):
        end = match.end()
        if end > 0:
            events.append((match.start(), end, "paragraph", "paragraph"))
    events.sort(key=lambda x: (x[1], x[0]))
    selected: list[CandidatePosition] = []
    last_token = -10**9
    for start, end, cue, kind in events:
        token_index = _token_count_at(text, end, tokenizer, token_ids)
        if token_index - last_token < min_gap_tokens:
            continue
        selected.append(CandidatePosition(
            candidate_id=len(selected), token_index=token_index,
            char_start=start, char_end=end, cue=cue, kind=kind,
            text=text[:end],
        ))
        last_token = token_index
        if len(selected) >= max_candidates:
            break
    return selected
