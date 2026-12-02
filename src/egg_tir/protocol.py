"""Structured agent messages over UTF-8 bytes or compact text fragments."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import re
from typing import Iterable, Literal


class Token(IntEnum):
    PAD = 0
    BOS = 1
    EOS = 2
    THINK = 3
    THINK_END = 4
    CALL = 5
    CALL_END = 6
    OBS = 7
    OBS_END = 8
    ANS = 9
    ANS_END = 10


BYTE_OFFSET = len(Token)
VOCAB_SIZE = BYTE_OFFSET + 256
_FRAGMENTS = (
    "SEARCH", "OPEN", "READ", "REV", "SHIFT", "SUM", "ADD", "PICK", "MOVE", "DROP",
    "PUT", "GET", "SCAN", "CHECK", "LOCK", "UNLOCK", "RESET", "STATUS", "SET", "PUSH",
    "POP", "PLACE", "WAIT", "RETRY", "OK", "ERR", "TOUT", "REJ", "ref", "Code ",
    " the ", " then ", " and ", "Return ", "Find ", "Read ", "Search ", "Open ",
    "index", "record", "archive", "reference", "digits", "state", "result", "step",
    "tool", " call", "answer", "retry", " -> ", ": ", ", ",
)
COMPACT_VOCAB_SIZE = VOCAB_SIZE + len(_FRAGMENTS)
_SPELLINGS = (
    "<PAD>", "<BOS>", "<EOS>", "<THINK>", "</THINK>", "<CALL>",
    "</CALL>", "<OBS>", "</OBS>", "<ANS>", "</ANS>",
)


class Vocabulary:
    """Payload text and protocol markers occupy disjoint token ranges."""

    size = VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        return [BYTE_OFFSET + value for value in text.encode("utf-8")]

    def decode_payload(self, ids: Iterable[int]) -> str:
        return bytes(value - BYTE_OFFSET for value in ids).decode("utf-8", errors="replace")

    def decode(self, ids: Iterable[int]) -> str:
        output = []
        pending: list[int] = []
        for token in ids:
            if BYTE_OFFSET <= token < self.size:
                pending.append(token)
                continue
            if not 0 <= token < BYTE_OFFSET:
                raise ValueError(f"Unknown token ID {token}")
            output.append(self.decode_payload(pending))
            pending.clear()
            output.append(_SPELLINGS[token])
        output.append(self.decode_payload(pending))
        return "".join(output)


class CompactVocabulary(Vocabulary):
    """Losslessly compress frequent tool/text fragments with UTF-8 byte fallback."""

    size = COMPACT_VOCAB_SIZE
    _pieces = tuple(piece.encode("utf-8") for piece in _FRAGMENTS)
    _ids = {piece.encode("utf-8"): VOCAB_SIZE + index for index, piece in enumerate(_FRAGMENTS)}
    _pattern = re.compile(b"|".join(re.escape(piece) for piece in sorted(_ids, key=len, reverse=True)))

    def encode(self, text: str) -> list[int]:
        source = text.encode("utf-8")
        tokens = []
        start = 0
        for match in self._pattern.finditer(source):
            tokens.extend(BYTE_OFFSET + value for value in source[start:match.start()])
            tokens.append(self._ids[match.group()])
            start = match.end()
        tokens.extend(BYTE_OFFSET + value for value in source[start:])
        return tokens

    def decode_payload(self, ids: Iterable[int]) -> str:
        decoded = bytearray()
        for token in ids:
            if token >= VOCAB_SIZE:
                decoded.extend(self._pieces[token - VOCAB_SIZE])
            else:
                decoded.append(token - BYTE_OFFSET)
        return decoded.decode("utf-8", errors="replace")


class Mode(IntEnum):
    ROOT = 0
    THINK = 1
    CALL = 2
    ANSWER = 3
    THINK_FULL = 4
    CALL_FULL = 5
    ANSWER_FULL = 6


_OPEN = {Token.THINK: Mode.THINK, Token.CALL: Mode.CALL, Token.ANS: Mode.ANSWER}
_CLOSE = {Mode.THINK: Token.THINK_END, Mode.CALL: Token.CALL_END, Mode.ANSWER: Token.ANS_END}
_FULL = {Mode.THINK: Mode.THINK_FULL, Mode.CALL: Mode.CALL_FULL, Mode.ANSWER: Mode.ANSWER_FULL}
_KINDS = {Mode.THINK: "think", Mode.CALL: "call", Mode.ANSWER: "answer"}
_FRAMES = {_KINDS[mode]: (opening, _CLOSE[mode]) for opening, mode in _OPEN.items()}
_ROOT_ACTIONS = (Token.EOS, Token.THINK, Token.CALL, Token.ANS)


@dataclass(frozen=True)
class Event:
    kind: Literal["think", "call", "answer", "eos"]
    text: str = ""


@dataclass
class Parser:
    """Parse only policy actions. Prompts and tool observations bypass this parser."""

    vocabulary: Vocabulary
    mode: Mode = Mode.ROOT
    _payload: list[int] = field(default_factory=list, init=False, repr=False)
    _finished: bool = field(default=False, init=False, repr=False)

    def action_mode(self, max_payload_tokens: int | None) -> Mode:
        if max_payload_tokens is not None and self.mode is not Mode.ROOT and len(self._payload) >= max_payload_tokens:
            return _FULL[self.mode]
        return self.mode

    def push(self, token: int) -> Event | None:
        if self.mode is Mode.ROOT:
            valid = token in _ROOT_ACTIONS
        else:
            valid = token == _CLOSE[self.mode] or BYTE_OFFSET <= token < self.vocabulary.size
        if self._finished or not valid:
            raise ValueError(f"Illegal action token {token} in {self.mode.name}")
        if self.mode is Mode.ROOT:
            if token == Token.EOS:
                self._finished = True
                return Event("eos")
            self.mode = _OPEN[token]
            return None
        if token != _CLOSE[self.mode]:
            self._payload.append(token)
            return None
        kind = _KINDS[self.mode]
        text = self.vocabulary.decode_payload(self._payload)
        self._payload.clear()
        self.mode = Mode.ROOT
        self._finished = kind == "answer"
        return Event(kind, text)


@dataclass(frozen=True)
class Protocol:
    vocabulary: Vocabulary = field(default_factory=Vocabulary)

    @classmethod
    def for_vocab_size(cls, size: int) -> Protocol:
        """Select the built-in vocabulary recorded in a model configuration."""
        if size == VOCAB_SIZE:
            return cls()
        if size == COMPACT_VOCAB_SIZE:
            return cls(CompactVocabulary())
        raise ValueError(f"No built-in protocol vocabulary has size {size}")

    def prompt(self, text: str) -> list[int]:
        return [Token.BOS, *self.vocabulary.encode(text)]

    def observation(self, status: str, text: str) -> list[int]:
        content = f"{status} {text}" if text else status
        return [Token.OBS, *self.vocabulary.encode(content), Token.OBS_END]

    def frame(self, kind: str, text: str) -> list[int]:
        try:
            opening, closing = _FRAMES[kind]
        except KeyError as exc:
            raise ValueError(f"Unknown action kind {kind!r}") from exc
        return [opening, *self.vocabulary.encode(text), closing]

    def new_parser(self) -> Parser:
        return Parser(self.vocabulary)

    @property
    def allowed_actions(self) -> tuple[tuple[int, ...], ...]:
        payload = tuple(range(BYTE_OFFSET, self.vocabulary.size))
        closures = (Token.THINK_END, Token.CALL_END, Token.ANS_END)
        return (_ROOT_ACTIONS, *((close, *payload) for close in closures), *((close,) for close in closures))
