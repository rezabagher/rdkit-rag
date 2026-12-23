"""Minimal client for a local Ollama server. Ollama is the only LLM
provider supported in this MVP - no cloud APIs, no provider abstraction.

Pseudocode:

    CHECK AVAILABLE:
        list the server's models (error IF it does not answer)
        error IF the model (":latest" when untagged) is not among them

    ASK(question, context):                     (rdkit-rag ask)
        send the system prompt, the context and the question
        stream the reply; FOR EACH piece:
            hide anything between <think> and </think>,
                even when a tag is split across pieces
            hold back trailing spaces until more text follows
            pass the visible text on as soon as it arrives
        RETURN all the visible text
        any server error, also mid-reply, is reported as an Ollama error

    COMPLETE(prompt):                           (rdkit-rag describe)
        one short reply: no system prompt, thinking off, temperature 0
"""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import closing

SYSTEM_PROMPT = """You are an assistant helping a developer understand the RDKit source code.

Answer primarily using the repository context provided to you.

Rules:

1. Do not invent files, functions, classes, or implementation details.
2. Prefer direct evidence from the retrieved repository context over general knowledge.
3. If something is not clearly supported by the retrieved context, say that it is uncertain.
4. If the retrieved context is insufficient, explicitly say:
"The retrieved repository context is not sufficient to answer this confidently."
5. Cite important technical claims using:
[file_path:start_line-end_line]
6. Keep answers technical and focused.
7. When explaining a process, clearly distinguish what is directly visible in the retrieved code from what is inferred.
"""

# Reasoning models (qwen3, deepseek-r1, ...) may emit their chain of thought
# inline as <think>...</think> depending on the Ollama version. That is not
# part of the answer, so strip it. A block left open (the reply was cut off
# while thinking) is dropped to the end.
_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)


class OllamaUnavailableError(Exception):
    pass


class OllamaModelNotFoundError(Exception):
    pass


class OllamaRequestError(Exception):
    pass


def _field(obj, name: str):
    """Read a field from either a dict (ollama-python < 0.4) or a pydantic
    response object (ollama-python >= 0.4)."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _content(response) -> str:
    """The message text of a chat response or of one streamed part."""
    message = _field(response, "message")
    return (_field(message, "content") if message is not None else None) or ""


def _normalize_model_name(name: str) -> str:
    """Ollama treats an untagged name as ':latest'. Only the last path
    segment can carry a tag ("registry.local:5000/qwen" is untagged)."""
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


class ThinkFilter:
    """strip_thinking for text that arrives in pieces: feed() returns the
    part that can be shown now, so the pieces add up to strip_thinking of
    the whole text. A <think> block is hidden even when a tag is split
    across pieces. Whitespace at the start is dropped (it usually follows
    </think>), and whitespace is held back until more text follows it."""

    _OPEN, _CLOSE = "<think>", "</think>"
    _TAG_RE = {tag: re.compile(re.escape(tag), re.IGNORECASE) for tag in (_OPEN, _CLOSE)}

    def __init__(self) -> None:
        self._pending = ""
        self._thinking = False
        self._started = False
        self._space = ""

    def feed(self, text: str) -> str:
        self._pending += text
        shown = []
        while True:
            tag = self._CLOSE if self._thinking else self._OPEN
            # Not self._pending.lower().find(tag): lower() can change the
            # length of a string ("İ"), and so every position after it.
            match = self._TAG_RE[tag].search(self._pending)
            if match is None:
                break
            if not self._thinking:
                shown.append(self._pending[: match.start()])
            self._pending = self._pending[match.end() :]
            self._thinking = not self._thinking
        # Hold back an ending that could be the start of a tag.
        keep = next(
            (
                n
                for n in range(min(len(tag) - 1, len(self._pending)), 0, -1)
                if self._pending[-n:].lower() == tag[:n]
            ),
            0,
        )
        if not self._thinking:
            shown.append(self._pending[: len(self._pending) - keep])
        self._pending = self._pending[len(self._pending) - keep :]
        return self._show("".join(shown))

    def flush(self) -> str:
        """The rest once the text is complete (an unclosed <think> block
        stays hidden, and so does whitespace at the end)."""
        rest, self._pending = ("" if self._thinking else self._pending), ""
        return self._show(rest)

    def _show(self, text: str) -> str:
        if not self._started:
            text = text.lstrip()
            self._started = bool(text)
        text = self._space + text
        shown = text.rstrip()
        self._space = text[len(shown) :]
        return shown


class OllamaClient:
    def __init__(self, model: str, host: str | None = None) -> None:
        self.model = model
        self.host = host

    def _client(self):
        # Imported lazily so commands that don't need Ollama (index, search)
        # don't require the `ollama` package to be importable.
        from ollama import Client

        return Client(host=self.host) if self.host else Client()

    def list_models(self) -> list[str]:
        """Return the names of locally available models.

        Raises OllamaUnavailableError if the server can't be reached.
        """
        try:
            response = self._client().list()
        except Exception as e:  # connection refused, timeout, bad host, ...
            raise OllamaUnavailableError(
                f"Could not reach Ollama at {self.host or 'the default host'}: {e}"
            ) from e

        names = []
        for m in _field(response, "models") or []:
            name = _field(m, "model") or _field(m, "name")
            if name:
                names.append(name)
        return names

    def check_available(self) -> None:
        """Raise a descriptive error if Ollama is down or the configured model
        hasn't been pulled. Matching is exact (after normalizing an untagged
        name to ':latest'): "qwen3:8b" must not be satisfied by "qwen3:1.7b".
        """
        names = self.list_models()
        wanted = _normalize_model_name(self.model)
        if not any(_normalize_model_name(n) == wanted for n in names):
            raise OllamaModelNotFoundError(
                f"Model '{self.model}' is not available in Ollama. "
                f"Installed models: {', '.join(names) or '(none)'}"
            )

    def is_available(self) -> bool:
        try:
            self.check_available()
        except (OllamaUnavailableError, OllamaModelNotFoundError):
            return False
        return True

    def complete(self, prompt: str, max_tokens: int) -> str:
        """A short reply to a single prompt: no system prompt, no thinking,
        temperature 0 (the same prompt gives the same reply)."""
        try:
            client = self._client()
            response = client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                think=False,
                options={"temperature": 0, "num_predict": max_tokens},
            )
        except Exception as e:
            raise OllamaRequestError(f"Ollama request failed: {e}") from e

        return strip_thinking(_content(response))

    def ask(self, question: str, context: str, on_text: Callable[[str], None] | None = None) -> str:
        """The answer to a question about the context, without any thinking.
        It is streamed: on_text, if given, receives each new piece of the
        answer as the model writes it."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Repository context:\n\n{context}\n\nQuestion: {question}",
            },
        ]
        shown = []
        # closing(): if on_text fails, the stream is closed at once, so
        # Ollama stops generating instead of finishing an abandoned answer.
        with closing(self._answer_pieces(messages)) as pieces:
            for piece in pieces:
                if piece:
                    shown.append(piece)
                    if on_text is not None:
                        on_text(piece)
        return "".join(shown)

    def _answer_pieces(self, messages: list[dict]):
        """The answer as the model streams it, without thinking (some pieces
        are empty). Ollama errors, also those while streaming, are raised as
        OllamaRequestError; an error in the caller's loop, such as a closed
        pipe while printing, never passes through here."""
        visible = ThinkFilter()
        try:
            for part in self._client().chat(model=self.model, messages=messages, stream=True):
                yield visible.feed(_content(part))
        except Exception as e:
            raise OllamaRequestError(f"Ollama request failed: {e}") from e
        yield visible.flush()
