"""Errors the model can read and act on.

Every expected failure is a `ClinicError` with a stable code, a sentence for the model to relay, and an optional hint
about what to do next. The tool wrapper turns it into a tool error (`isError: true`) whose text starts with
`[code]`, so a client can branch on the code and a model can read the sentence. Anything else is a bug: the caller
sees a generic message and the details stay in the server log.
"""

from __future__ import annotations

from typing import Literal

ErrorCode = Literal[
    "forbidden",
    "rate_limited",
    "invalid_input",
    "not_found",
    "not_verified",
    "verification_failed",
    "verification_locked",
    "slot_unavailable",
    "outside_hours",
    "hold_expired",
    "late_cancellation",
    "too_many_appointments",
    "cannot_confirm",
    "emergency",
    "internal",
]


class ClinicError(Exception):
    def __init__(self, code: ErrorCode, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message
        self.hint = hint

    def render(self) -> str:
        text = f"[{self.code}] {self.message}"
        return f"{text}\nNext: {self.hint}" if self.hint else text


def invalid(message: str, hint: str | None = None) -> ClinicError:
    return ClinicError("invalid_input", message, hint)


def not_found(message: str, hint: str | None = None) -> ClinicError:
    return ClinicError("not_found", message, hint)
