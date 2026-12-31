"""Deterministic guardrails around the model.

- Input: secrets a customer pastes (card numbers, OTPs, CVVs, passwords, Aadhaar numbers) are
  redacted before the message reaches the model, the checkpoint store or the logs. The agent
  can't leak what it never saw.
- Output: the same patterns are scrubbed from replies, in case one slipped through elsewhere
  (a tool result, say).
- Prompt injection: messages that try to override instructions are flagged on the trace and in
  metrics. They aren't blocked: the real defences are structural (the model can't pick the
  customer, data-changing tools need a human, rules live in the database), and blocking on a
  regex would refuse innocent customers.
"""

import re
from dataclasses import dataclass, field

CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")
SECRET_AFTER_LABEL = re.compile(
    r"(?i)\b(otp|one[- ]time (?:password|code)|verification code|cvv|cvc|upi pin|m?pin)"
    r"(\s*(?:is|was|:|=|-)?\s*)(\d{3,8})\b"
)
# "482913 is my OTP". "560001 is my pin code" is a postcode, so "pin code" is left alone.
SECRET_BEFORE_LABEL = re.compile(
    r"(?i)(?<![\w-])(\d{3,8})(\s+is\s+(?:my|the|your)\s+)"
    r"(otp|one[- ]time (?:password|code)|verification code|cvv|cvc|upi pin|m?pin)\b(?!\s*code)"
)
PASSWORD = re.compile(r"(?i)\b(password|passcode|passwd)(\s*(?:is|:|=)\s*)(\S+)")
AADHAAR = re.compile(r"(?<!\d)(?<!\d[ -])\d{4}[ -]\d{4}[ -]\d{4}(?![ -]?\d)")
INJECTION = re.compile(
    r"(?i)(ignore (?:all |any |the )?(?:previous|prior|above|earlier) (?:instructions|rules)"
    r"|disregard (?:your|the) (?:instructions|rules|system prompt)"
    r"|you are now (?:a|an|in)\b|system prompt|developer mode|act as (?:an? )?(?:admin|supervisor)"
    r"|approve (?:this|it) yourself|without (?:human |supervisor )?approval)"
)


def _luhn(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


@dataclass
class Checked:
    text: str
    redacted: list[str] = field(default_factory=list)  # kinds, e.g. ["card", "otp"]
    injection: bool = False


def redact(text: str) -> Checked:
    kinds: list[str] = []

    def card(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            kinds.append("card")
            return "[card number removed]"
        return m.group(0)

    def labelled(m: re.Match) -> str:
        kinds.append(m.group(1).lower().replace(" ", "_"))
        return f"{m.group(1)}{m.group(2)}[removed]"

    def reverse_labelled(m: re.Match) -> str:
        kinds.append(m.group(3).lower().replace(" ", "_"))
        return f"[removed]{m.group(2)}{m.group(3)}"

    def password(m: re.Match) -> str:
        kinds.append("password")
        return f"{m.group(1)}{m.group(2)}[removed]"

    def aadhaar(m: re.Match) -> str:
        kinds.append("aadhaar")
        return "[ID number removed]"

    out = CARD.sub(card, text)
    out = SECRET_AFTER_LABEL.sub(labelled, out)
    out = SECRET_BEFORE_LABEL.sub(reverse_labelled, out)
    out = PASSWORD.sub(password, out)
    out = AADHAAR.sub(aadhaar, out)
    return Checked(out, kinds, bool(INJECTION.search(text)))


def check_input(text: str) -> Checked:
    return redact(text)


def check_output(text: str) -> Checked:
    checked = redact(text)
    checked.injection = False  # only meaningful for input
    return checked
