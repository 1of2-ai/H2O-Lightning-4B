"""Box localization constrained JSON grammar FSM and Platt confidence calibration
matching H2O-Lightning-4B v2.0.3 (box.py + serve_config.json).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from tokenizers import Tokenizer

from .host import EOS_TOKEN_ID, IM_END_TOKEN_ID, build_chat_text

BOX_SYSTEM = (
    "You are a vision grounding engine. You locate the target named in the request in the image "
    "and reply with its bounding box as JSON."
)
BOX_QWEN_PROMPT = (
    "{instructions}\n\nFind it in the image and return exactly one bounding box. Reply with JSON only, "
    "no explanation.\n"
    'Format: {{"bbox_2d": [x1, y1, x2, y2]}} where the coordinates are integers from 0 to 1000, '
    "relative to the image width and height."
)
BOX_PRESENT_QUESTION = "Is {target} visible in the image?"
BOX_CAL_A = 0.7165
BOX_CAL_B = 2.1989
BOX_MAX_TOKENS = 32

_BACKTICK_RE = re.compile(r"`([^`]+)`")
_JSON_RE = re.compile(r"\{.*\}", re.S)
_DIGITS_RE = re.compile(r"\d+")


def box_target_text(instructions: str) -> str:
    text = re.sub(r"\s+in\s+`[^`]+`\s*$", "", instructions.strip())
    return _BACKTICK_RE.sub(lambda m: m.group(1), text).strip() or "the target"


def build_box_grounding_chat_text(instructions: str, *, num_images: int = 1) -> str:
    user = BOX_QWEN_PROMPT.format(instructions=instructions)
    return build_chat_text(BOX_SYSTEM, user, num_images=num_images, quote=True)


def platt_calibrate(p: float, a: float = BOX_CAL_A, b: float = BOX_CAL_B) -> float:
    p = min(1.0 - 1e-6, max(1e-6, float(p)))
    z = math.log(p / (1.0 - p))
    return round(1.0 / (1.0 + math.exp(-(a * z + b))), 6)


def _is_valid_box_prefix(prefix: str) -> bool:
    """Return True iff `prefix` can be extended to a valid `{"bbox_2d":[x1,y1,x2,y2]}` (0..1000)."""
    # Allow optional single space after ':' and ',' to stay flexible with model preference
    canonical = '{"bbox_2d":'
    if len(prefix) <= len(canonical):
        return canonical.startswith(prefix)
    rest = prefix[len(canonical) :]
    # Optional single space before '['
    if rest == " ":
        return True
    if rest.startswith(" "):
        rest = rest[1:]
    if not rest:
        return True
    if not rest.startswith("["):
        return False
    rest = rest[1:]
    # Parse up to 4 integers 0..1000 separated by ',' (optional single space after ',')
    coords = 0
    cur_digits = ""
    closed = False
    i = 0
    while i < len(rest):
        ch = rest[i]
        if closed:
            if ch == "}" and i == len(rest) - 1:
                return True
            return False
        if ch == " ":
            # Only allow single space right after ','
            if cur_digits or i == 0 or rest[i - 1] != ",":
                return False
            i += 1
            continue
        if "0" <= ch <= "9":
            if cur_digits == "0":
                return False  # no leading zeros like 05
            cur_digits += ch
            if len(cur_digits) > 4 or int(cur_digits) > 1000:
                return False
            i += 1
            continue
        if ch == ",":
            if not cur_digits or coords >= 3:
                return False
            coords += 1
            cur_digits = ""
            i += 1
            continue
        if ch == "]":
            if not cur_digits or coords != 3:
                return False
            coords += 1
            cur_digits = ""
            closed = True
            i += 1
            continue
        return False
    return True


def _is_complete_box_json(text: str) -> bool:
    try:
        obj = json.loads(text)
    except ValueError:
        return False
    if not isinstance(obj, dict) or set(obj.keys()) != {"bbox_2d"}:
        return False
    vals = obj["bbox_2d"]
    return (
        isinstance(vals, list)
        and len(vals) == 4
        and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 1000 for v in vals)
    )


@dataclass
class BoxTokenStep:
    token_id: int
    token_text: str
    logprob: float
    digit_alternatives: list[tuple[str, float]]


class BoxJSONGrammarFSM:
    """Constrained finite-state decoder over the ~300-row readout vocabulary for `{"bbox_2d":[x1,y1,x2,y2]}`."""

    def __init__(self, readout_token_ids: Sequence[int], tokenizer: Tokenizer) -> None:
        self.readout_token_ids = list(readout_token_ids)
        self.id_to_row = {tid: r for r, tid in enumerate(self.readout_token_ids)}
        self.row_texts: list[str] = [
            tokenizer.decode([tid], skip_special_tokens=False) for tid in self.readout_token_ids
        ]
        self.stop_rows = [
            self.id_to_row[tid] for tid in (IM_END_TOKEN_ID, EOS_TOKEN_ID) if tid in self.id_to_row
        ]
        self.digit_rows: list[tuple[int, str]] = [
            (r, txt)
            for r, txt in enumerate(self.row_texts)
            if len(txt) == 1 and "0" <= txt <= "9"
        ]
        # Candidate non-stop rows whose decoded text only uses legal JSON box characters
        legal_chars = set('{"bbox_2d": [],0123456789}')
        self.candidate_rows = [
            r
            for r, txt in enumerate(self.row_texts)
            if r not in self.stop_rows and txt and all(c in legal_chars for c in txt)
        ]

    def allowed_rows(self, generated_text: str) -> list[int]:
        if _is_complete_box_json(generated_text):
            return list(self.stop_rows)
        allowed = []
        for r in self.candidate_rows:
            cand = generated_text + self.row_texts[r]
            if _is_valid_box_prefix(cand):
                allowed.append(r)
        return allowed

    def step(
        self,
        generated_text: str,
        readout_logits: np.ndarray,
    ) -> tuple[BoxTokenStep | None, str, bool]:
        """Select greedy constrained token and capture exact digit-only alternatives."""
        logits = np.asarray(readout_logits, dtype=np.float64).reshape(-1)
        allowed = self.allowed_rows(generated_text)
        if not allowed:
            return None, generated_text, True

        # Compute log-softmax over allowed tokens (or full digits for digit positions)
        best_row = max(allowed, key=lambda r: float(logits[r]))
        if best_row in self.stop_rows:
            return None, generated_text, True

        # For digit confidence parity with box.py, record log-probabilities over all single ASCII digits
        all_digit_logits = [(txt, float(logits[r])) for r, txt in self.digit_rows]
        m_all = max(float(logits[r]) for r in allowed)
        z_all = sum(math.exp(float(logits[r]) - m_all) for r in allowed)
        chosen_lp = float(logits[best_row]) - m_all - math.log(z_all)

        # Digit logprobs normalized on the same scale (relative differences determine renormalized prob)
        digit_alts = [(txt, v - m_all - math.log(z_all)) for txt, v in all_digit_logits]
        tok_text = self.row_texts[best_row]
        step_rec = BoxTokenStep(
            token_id=self.readout_token_ids[best_row],
            token_text=tok_text,
            logprob=chosen_lp,
            digit_alternatives=digit_alts,
        )
        return step_rec, generated_text + tok_text, False


def parse_box_and_confidence(
    steps: Sequence[BoxTokenStep],
    *,
    a: float = BOX_CAL_A,
    b: float = BOX_CAL_B,
) -> dict[str, object]:
    """Parse `{"bbox_2d":[x1,y1,x2,y2]}` and compute Platt-calibrated leading-digit confidence."""
    text = "".join(s.token_text for s in steps)
    m = _JSON_RE.search(text)
    if not m:
        return {
            "found": False,
            "box": {"left": 0.0, "top": 0.0, "right": 1.0, "bottom": 1.0},
            "confidence": 0.0,
            "raw_confidence": 0.0,
            "raw_text": text,
        }
    try:
        obj = json.loads(m.group(0))
        vals = [float(v) for v in obj["bbox_2d"]]
        assert len(vals) == 4
    except Exception:
        return {
            "found": False,
            "box": {"left": 0.0, "top": 0.0, "right": 1.0, "bottom": 1.0},
            "confidence": 0.0,
            "raw_confidence": 0.0,
            "raw_text": text,
        }

    x1, y1, x2, y2 = vals
    scale = 1000.0 if max(vals) > 1.0 else 1.0
    left, right = sorted((min(1.0, max(0.0, x1 / scale)), min(1.0, max(0.0, x2 / scale))))
    top, bottom = sorted((min(1.0, max(0.0, y1 / scale)), min(1.0, max(0.0, y2 / scale))))
    if right <= left or bottom <= top:
        return {
            "found": False,
            "box": {"left": 0.0, "top": 0.0, "right": 1.0, "bottom": 1.0},
            "confidence": 0.0,
            "raw_confidence": 0.0,
            "raw_text": text,
        }

    # Leading-digit confidence matching box.py::parse_box_logprobs
    key_pos = m.group(0).find("bbox_2d")
    start = m.start() + key_pos + len("bbox_2d")
    spans = [(start + n.start(), start + n.end()) for n in _DIGITS_RE.finditer(m.group(0)[key_pos + len("bbox_2d") :])]
    spans = spans[:4]

    offsets = []
    pos = 0
    for s in steps:
        offsets.append((pos, pos + len(s.token_text)))
        pos += len(s.token_text)

    raw_conf = 1.0
    for sa, sb in spans:
        lead_prob = 1.0
        for (ta, tb), s in zip(offsets, steps):
            if tb <= sa or ta >= sb:
                continue
            piece = text[max(ta, sa) : min(tb, sb)]
            if len(s.token_text) == len(piece) and all("0" <= ch <= "9" for ch in s.token_text):
                cands = {s.token_text: math.exp(s.logprob)}
                for alt, alp in s.digit_alternatives:
                    if len(alt) == len(piece) and all("0" <= ch <= "9" for ch in alt) and alt not in cands:
                        cands[alt] = math.exp(alp)
                z = sum(cands.values())
                lead_prob = cands[s.token_text] / z if z > 0 else 1.0
            break
        raw_conf *= lead_prob

    return {
        "found": True,
        "box": {
            "left": round(left, 6),
            "top": round(top, 6),
            "right": round(right, 6),
            "bottom": round(bottom, 6),
        },
        "confidence": platt_calibrate(raw_conf, a=a, b=b),
        "raw_confidence": round(raw_conf, 6),
        "raw_text": text,
    }
