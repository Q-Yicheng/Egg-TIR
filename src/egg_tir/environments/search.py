"""Synthetic two-hop retrieval with fuzzy ranking and episode-local evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from random import Random
from typing import ClassVar, Iterable

from .base import ExpertEvent, Task, content_id, expert_steps
from .tools import Argument, Sandbox, Tool, ToolError, ToolRegistry


def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", text.casefold()))


@dataclass(frozen=True)
class _Document:
    doc_id: str
    title: str
    body: str
    aliases: tuple[str, ...] = ()
    requires: str | None = None
    query_key: str | None = None

    def relevance(self, query: tuple[str, ...]) -> float:
        terms = _words(self.title + " " + " ".join(self.aliases))
        scores = [
            max(SequenceMatcher(None, word, term).ratio() for term in terms)
            for word in query
        ]
        return sum(score if score >= 0.74 else 0.0 for score in scores) / len(query)


@dataclass(frozen=True)
class _Corpus:
    topic: str
    key: str
    source: _Document
    target: _Document
    distractors: tuple[_Document, ...]

    @property
    def documents(self) -> tuple[_Document, ...]:
        return (self.source, self.target, *self.distractors)


@dataclass
class _SearchState:
    corpus: _Corpus
    top_k: int
    discovered: dict[str, _Document] = field(default_factory=dict)
    opened: set[str] = field(default_factory=set)

    def can_search(self, doc: _Document, query: tuple[str, ...]) -> bool:
        return doc.requires is None or (doc.requires in self.opened and doc.query_key in query)


def _search(state: _SearchState, query: str) -> str:
    words = _words(query)
    if not words:
        return "EMPTY"
    matches = [
        (doc.relevance(words), doc)
        for doc in state.corpus.documents
        if state.can_search(doc, words)
    ]
    matches.sort(key=lambda pair: (-pair[0], pair[1].doc_id))
    documents = [doc for score, doc in matches[:state.top_k] if score > 0]
    state.discovered.update((doc.doc_id, doc) for doc in documents)
    return "; ".join(f"{doc.doc_id} {doc.title}" for doc in documents) or "EMPTY"


def _open(state: _SearchState, doc_id: str) -> str:
    doc = state.discovered.get(doc_id.casefold())
    if doc is None:
        raise ToolError("search for the document first", "REJ")
    state.opened.add(doc.doc_id)
    return doc.body


def _has_evidence(_: Task, state: object, __: str | None) -> bool:
    return isinstance(state, _SearchState) and state.corpus.target.doc_id in state.opened


_TOPICS = (
    ("atlas", "chart"),
    ("beacon", "lantern"),
    ("cipher", "cryptogram"),
    ("fossil", "relic"),
)


@dataclass(frozen=True)
class SearchEnvironment:
    top_k: int = 3
    expert_styles: ClassVar[tuple[str, ...]] = ("think", "tools", "retry")

    def __post_init__(self) -> None:
        if not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")

    def sample(self, rng: Random) -> Task:
        topic, alias = rng.choice(_TOPICS)
        ids = rng.sample(range(10, 100), 4)
        source_id, target_id, archive_id, general_id = (f"d{number}" for number in ids)
        key = f"ref{rng.randrange(100, 1000)}"
        answer = str(rng.randrange(10, 100))
        corpus = _Corpus(
            topic=topic,
            key=key,
            source=_Document(source_id, f"{topic} index", f"Search {key}.", (alias,)),
            target=_Document(
                target_id, f"{key} record", f"Code {answer}.", requires=source_id, query_key=key
            ),
            distractors=(
                _Document(archive_id, f"{topic}s archive", "Archived. No code.", (alias + "s",)),
                _Document(general_id, "general index", "Reference material only."),
            ),
        )
        catalog = f"{rng.getrandbits(32):08x}"
        prompt = f"Catalog {catalog}: find {topic} code. SEARCH, OPEN, and follow the reference."
        task_id = content_id("search", prompt, ids, key, answer)
        return Task(prompt, answer, corpus, task_id, "multihop")

    def start(self, task: Task, seed: int) -> Sandbox:
        state = _SearchState(self._corpus(task), self.top_k)
        registry = ToolRegistry(
            [
                Tool("SEARCH", (Argument("query"),), _search),
                Tool("OPEN", (Argument("doc_id"),), _open),
            ]
        )
        return Sandbox(task, registry, state, verify=_has_evidence)

    def expert(self, task: Task, style: str) -> Iterable[ExpertEvent]:
        corpus = self._corpus(task)
        calls = (
            f"SEARCH {corpus.topic}",
            f"OPEN {corpus.source.doc_id}",
            f"SEARCH {corpus.key}",
            f"OPEN {corpus.target.doc_id}",
        )
        return expert_steps(task.answer, calls, style, "Get the reference from its index.")

    @staticmethod
    def _corpus(task: Task) -> _Corpus:
        if not isinstance(task.data, _Corpus):
            raise ValueError("Expected a search task")
        return task.data
