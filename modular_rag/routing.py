"""Interchangeable routers produce an explicit, bounded retrieval plan."""

from dataclasses import asdict, dataclass
import re
from typing import Protocol

from .lexical import query_codes, tokenize


@dataclass(frozen=True)
class Step:
    retriever: str
    query: str


@dataclass(frozen=True)
class Plan:
    route: str
    reason: str
    steps: list[Step]

    def to_dict(self):
        return asdict(self)


class Router(Protocol):
    def plan(self, question: str, vocabulary: set[str]) -> Plan: ...


class FixedRouter:
    def __init__(self, retriever: str):
        if retriever not in {"keyword", "semantic"}:
            raise ValueError("Unknown fixed retriever.")
        self.retriever = retriever

    def plan(self, question, vocabulary):
        return Plan(self.retriever, "Fixed router selected by configuration.", [Step(self.retriever, question)])


# A coordinating word starts a new question only when a question word or auxiliary
# follows it: "..., and would any tuition be refunded?" splits, while "I lost my
# phone and cannot sign in" or "terms and conditions" do not.
_QUESTION_START = (r"(?:what|when|where|which|who|whom|whose|how|why|is|are|was|were|am|can|could|"
                   r"do|does|did|will|would|should|shall|must|may|might|has|have|had)\b")
_NEW_QUESTION = re.compile(r",?\s+(?:and|but|also)\s+(?=" + _QUESTION_START + ")", re.I)
_SEPARATE_QUESTIONS = re.compile(r"\?\s+(?=\S)")
_AND = re.compile(r",?\s+and\s+", re.I)
MIN_CLAUSE_TERMS = 2      # content terms in each clause of a question split
MIN_TOPIC_TERMS = 3       # content terms in the non-code side of a code + topic split


def _clean(part):
    return part.strip(" ,;?.")


def _terms(part):
    return len(tokenize(part))


def split_question(question, vocabulary):
    """Return (parts, reason) for a multi-part question, or ([], None).

    Three bounded patterns, checked in order:
    1. separate questions:  "What is X? When is Y?"
    2. coordinated clauses: "Can I withdraw in week six, and would any tuition be refunded?"
    3. code + topic:        "What are the CS-301 prerequisites and the late submission penalty?"
       (exactly one side names a known code; the other is a substantial topic)
    """
    for pattern, reason in ((_SEPARATE_QUESTIONS, "Separate questions"),
                            (_NEW_QUESTION, "Coordinated question clauses")):
        parts = [_clean(p) for p in pattern.split(question) if _clean(p)]
        if len(parts) >= 2 and all(_terms(p) >= MIN_CLAUSE_TERMS for p in parts):
            return parts, reason
    for match in _AND.finditer(question):
        left, right = _clean(question[:match.start()]), _clean(question[match.end():])
        left_codes, right_codes = bool(query_codes(left, vocabulary) & vocabulary), bool(query_codes(right, vocabulary) & vocabulary)
        if left_codes != right_codes:
            topic = right if left_codes else left
            if _terms(topic) >= MIN_TOPIC_TERMS:
                return [left, right], "A known code plus a separate topic"
    return [], None


class AdaptiveRouter:
    def plan(self, question, vocabulary):
        codes = query_codes(question, vocabulary) & vocabulary
        parts, reason = split_question(question, vocabulary)
        if parts:
            # Bounded plan: at most two clause queries; later clauses join the second.
            if len(parts) > 2:
                parts = [parts[0], " and ".join(parts[1:])]
            # Always preserve the original query; clauses supplement it, never replace it.
            steps = [Step("semantic", question)]
            for part in parts:
                method = "keyword" if query_codes(part, vocabulary) & vocabulary else "semantic"
                steps.append(Step(method, part))
            return Plan("multi_query", f"{reason}: retrieve the whole question and each part.", steps)
        if codes:
            return Plan("keyword", "Known policy/course identifier detected.", [Step("keyword", question)])
        return Plan("semantic", "Natural-language question without a known identifier.", [Step("semantic", question)])
