"""Hybrid retrieval with separate candidate and prompt authorization boundaries."""

from collections import Counter
from dataclasses import dataclass
from math import sqrt
import re
from uuid import uuid4

from policy import ACL, Account, Key, Principal, Source

ALIASES = {"launch": "release", "roadmap": "plan", "rollout": "release"}


def terms(text: str) -> Counter:
    return Counter(re.findall(r"\w+", text.casefold()))


def vector(tokens: Counter) -> dict[str, float]:
    """A tiny normalized bag of concepts, so experiments need no model download."""
    counts = Counter()
    for word, count in tokens.items():
        counts[ALIASES.get(word, word)] += count
    norm = sqrt(sum(n * n for n in counts.values()))
    return {word: n / norm for word, n in counts.items()}


@dataclass(frozen=True)
class Chunk:
    key: Key
    paragraph: int
    text: str
    keywords: Counter
    embedding: dict[str, float]


@dataclass(frozen=True)
class Answer:
    handle: str
    context: tuple[Chunk, ...]
    summary: str


@dataclass(frozen=True)
class Result:
    answer: Answer
    cache: str
    candidates: int
    rejected: int


class Search:
    """Server-side state. Public operations accept an already authenticated account."""

    def __init__(self, source: Source):
        self.source = source
        self._texts: dict[Key, str] = {}
        self._chunks: dict[Key, tuple[Chunk, ...]] = {}
        self._policies: dict[Key, ACL | None] = {}
        self._groups: dict[Account, frozenset[str]] = {}
        self._cache: dict[tuple, Answer] = {}
        self._history: dict[str, Answer] = {}
        self.embeddings_built = 0
        self.reconcile()

    def sync_document(self, key: Key) -> None:
        """Apply one source event. ACL changes leave all chunk vectors intact."""
        self._cache.clear()
        doc = self.source.documents.get(key)
        if doc is None:
            for store in (self._texts, self._chunks, self._policies):
                store.pop(key, None)
            return
        self._policies[key] = self.source.policy(key)
        if self._texts.get(key) == doc.text:
            return
        rows = []
        for i, paragraph in enumerate(doc.text.splitlines()):
            if paragraph.strip():
                words = terms(paragraph)
                rows.append(Chunk(key, i, paragraph, words, vector(words)))
        self.embeddings_built += len(rows)
        self._texts[key], self._chunks[key] = doc.text, tuple(rows)

    def reconcile(self) -> None:
        """Full sweep also detects missed deletions, folder changes and new groups."""
        self._cache.clear()
        self._groups = self.source.users.copy()
        for key in self._texts.keys() | self.source.documents.keys():
            self.sync_document(key)

    def _rank(self, actor: Principal, query: str, mode: str) -> list[Chunk]:
        query_words = terms(query)
        query_vec = vector(query_words)
        hits = []
        for key, rows in self._chunks.items():
            if key[0] != actor.account[0]:
                continue
            acl = self._policies[key]
            if mode == "two-stage" and not (acl and acl.permits(actor)):
                continue
            # Both retrieval channels share the same eligibility predicate.
            for chunk in rows:
                cosine = sum(chunk.embedding.get(t, 0) * v for t, v in query_vec.items())
                overlap = len(query_words.keys() & chunk.keywords.keys())
                score = 0.8 * cosine + 0.2 * overlap / max(1, len(query_words))
                if score > 0:
                    hits.append((score, chunk))
        hits.sort(key=lambda h: (-h[0], h[1].key, h[1].paragraph))
        return [chunk for _, chunk in hits]

    def _verified(self, account: Account, rows: tuple[Chunk, ...]) -> bool:
        # A content edit rebuilds the entire document, even when one paragraph
        # survives verbatim. ACL-only updates keep the original chunk objects.
        return bool(rows) and all(
            any(row is current for current in self._chunks.get(row.key, ()))
            and self.source.readable(account, row.key, self._texts[row.key])
            for row in rows
        )

    def share(self, account: Account, handle: str) -> str:
        """Resolve a stored answer for a recipient, requiring every citation."""
        answer = self._history.get(handle)
        if not answer or not self._verified(account, answer.context):
            raise PermissionError("Answer unavailable")
        return answer.summary

    def ask(self, account: Account, query: str, *, mode: str = "two-stage",
            k: int = 3, extra: int = 0) -> Result:
        if mode not in {"post", "two-stage"} or k < 1 or extra < 0 or not terms(query):
            raise ValueError("Use a nonempty query, a known mode, k >= 1 and extra >= 0")
        current = self.source.identity(account)
        replica = Principal(account, self._groups.get(account, frozenset()))
        # Exact queries avoid equating text with different meaning. Scope by identity
        # and effective group set even when the candidate filter is stale.
        cache_key = (current, mode, query, k, extra)
        cached = self._cache.get(cache_key)
        status = "miss"
        if cached:
            if self._verified(account, cached.context):
                return Result(cached, "hit", 0, 0)
            del self._cache[cache_key]
            status = "invalidated"

        candidates = self._rank(replica, query, mode)[:k + extra]
        allowed = {key: self.source.readable(account, key, self._texts[key])
                   for key in {row.key for row in candidates}}
        context = tuple(row for row in candidates if allowed[row.key])[:k]
        # The extractive answer receives only the verified prompt context.
        summary = "\n".join(f"[{c.key[1]}] {c.text}" for c in context)
        answer = Answer(uuid4().hex, context, summary or "No verified evidence.")
        rejected = sum(not allowed[c.key] for c in candidates)
        if context:
            self._history[answer.handle] = answer
            # A partial result during an outage should not hide subsequent recovery.
            if not rejected:
                self._cache[cache_key] = answer
        return Result(answer, status, len(candidates), rejected)
