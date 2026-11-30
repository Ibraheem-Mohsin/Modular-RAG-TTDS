"""Generators and citation checks are replaceable independently of retrieval."""

from dataclasses import asdict, dataclass
import json
import os
import re
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .context import ABSTENTION
from .environment import load_project_env
from .lexical import tokenize


class Generator(Protocol):
    def generate(self, question, context) -> str: ...


def citation_labels(text):
    labels = set()
    pattern = r"\[\s*(S\d+(?:\s*(?:,|;|and|&|[-–—])\s*S\d+)*)\s*\]"
    for group in re.finditer(pattern, text):
        for part in re.split(r"\s*(?:,|;|\band\b|&)\s*", group.group(1)):
            bounds = [int(n) for n in re.findall(r"S(\d+)", part)]
            if len(bounds) == 2 and 0 < bounds[1]-bounds[0] <= 50:
                labels.update(f"S{n}" for n in range(bounds[0], bounds[1]+1))
            else:
                labels.update(f"S{n}" for n in bounds)
    return labels


def is_abstention(text):
    text = text.replace("’", "'").replace("‘", "'").casefold()
    text = " ".join(re.sub(r"[^\w' ]+", " ", text).split())
    return bool(re.fullmatch(r"i (?:do not|don't) have enough evidence(?: in the (?:indexed documents|supplied excerpts|provided excerpts|excerpts))? to answer (?:that|this|the|your)(?: question)?", text))


class OpenAIGenerator:
    def __init__(self, config, api_key=None):
        self.config, self.api_key = config, api_key

    def generate(self, question, context):
        load_project_env()
        key = (self.api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not key:
            raise ValueError("Set OPENAI_API_KEY in .env or the environment. Use --generator extractive for an API-free preview.")
        payload = {"model":self.config.model, "input":context.messages(question), "store":False,
                   "stream":False, "max_output_tokens":self.config.max_output_tokens}
        if self.config.model == "gpt-6-luna":
            payload["reasoning"] = {"effort":self.config.reasoning_effort}
        request = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                          headers={"Content-Type":"application/json", "Authorization":f"Bearer {key}"}, method="POST")
        try:
            with urlopen(request, timeout=60) as response:
                result = json.loads(response.read())
            if not isinstance(result, dict):
                raise ValueError("Unexpected API response format.")
            if result.get("status") != "completed" or result.get("error"):
                raise ValueError("API response incomplete. Increase max_output_tokens in the configuration or shorten the context.")
            parts = []
            for item in result["output"]:
                if item.get("type") != "message" or item.get("role") != "assistant":
                    continue
                for part in item["content"]:
                    if part.get("type") == "refusal":
                        raise ValueError("The API declined this request. Rephrase the question.")
                    if part.get("type") == "output_text":
                        parts.append(part["text"])
            text = "\n".join(parts).strip()
            if not text:
                raise ValueError("API returned no answer text.")
            return text
        except HTTPError as error:
            guidance = {401:"Check OPENAI_API_KEY.", 403:"Check model access.", 404:"Check model name and access.",
                        429:"Check API credits, quota and rate limits."}.get(error.code, "Check API settings or retry later.")
            # Raw provider errors can mention key fragments; never echo them.
            raise ValueError(f"OpenAI HTTP {error.code}. {guidance}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise ValueError("Cannot reach the OpenAI API. Check your connection or use the extractive preview.") from error
        except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
            raise ValueError("Unexpected API response format.") from error


class ExtractiveGenerator:
    def generate(self, question, context):
        terms, sentences, seen = set(tokenize(question)), [], set()
        for source in context.sources:
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", source["text"]):
                key = " ".join(sentence.casefold().split())
                if key and key not in seen:
                    sentences.append((len(terms & set(tokenize(sentence))), len(sentences), sentence, source["label"]))
                    seen.add(key)
        chosen = sorted(sentences, key=lambda row:(-row[0], row[1]))[:4]
        return "Extractive preview (no LLM):\n" + "\n".join(f"- {sentence} [{label}]" for _, _, sentence, label in chosen)


@dataclass
class Answer:
    text: str
    generator: str
    model: str | None
    abstained: bool
    abstained_by: str | None
    citation_valid: bool
    warning: str | None = None

    def to_dict(self):
        return asdict(self)


def validate_answer(text, config):
    if is_abstention(text):
        return Answer(text, config.generator, config.model if config.generator == "openai" else None, True, "model", True)
    return Answer(text, config.generator, config.model if config.generator == "openai" else None, False, None, False)
