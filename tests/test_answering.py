"""Tests for building the context and streaming answers.

Pseudocode:

    CONTEXT:
        give the context builder more results than fit
        CHECK it stays under the limit, keeps at least part of the top
            result, shrinks a cut result's line range, and lists as
            sources only what the model saw
        CHECK Python names and called implementations are in the context
    OLLAMA CLIENT:
        CHECK model names must match exactly (qwen3:8b is not qwen3:1.7b)
        CHECK an error while creating the client is an Ollama error
    THINKING:
        split a sample reply at every possible point
        CHECK the streamed text always equals the reply without <think>
        CHECK an unclosed <think> stays hidden and trailing spaces wait
    STREAMING (with a fake Ollama):
        CHECK pieces arrive without thinking and add up to the answer
        CHECK an error mid-reply is an Ollama error, an error while
            printing is not, and the stream is closed
        CHECK the context is shown before the answer starts
"""

import pytest

from rdkit_rag.answering import answer_question, build_context, describe_pair, select_context
from rdkit_rag.models import Chunk
from rdkit_rag.ollama_client import (
    OllamaClient,
    OllamaModelNotFoundError,
    OllamaRequestError,
    ThinkFilter,
    strip_thinking,
)
from rdkit_rag.retriever import SearchResult


def _result(i: int, size: int) -> SearchResult:
    return SearchResult(
        chunk=Chunk(
            id=str(i),
            file_path=f"f{i}.cpp",
            language="C++",
            symbol_name=f"s{i}",
            start_line=1,
            end_line=2,
            content="x" * size,
        ),
        score=1.0 - i / 10,
    )


def test_context_respects_limit_and_sources_match_included_chunks():
    results = [_result(i, 1000) for i in range(10)]
    context, included = select_context(results, max_chars=2500)
    assert len(context) <= 2500
    assert 0 < len(included) < len(results)
    # Every included source must actually appear in the context.
    for r in included:
        assert r.chunk.file_path in context
    assert results[len(included)].chunk.file_path not in context


def test_first_chunk_is_truncated_rather_than_exceeding_limit():
    context, included = select_context([_result(0, 50_000)], max_chars=1000)
    assert len(context) <= 1000
    assert len(included) == 1
    assert context.endswith("[truncated]")


def test_strip_thinking():
    assert strip_thinking("<think>\nhmm\n</think>\n\nAnswer.") == "Answer."


class _FakeOllama(OllamaClient):
    def __init__(self, model, installed):
        super().__init__(model)
        self._installed = installed

    def list_models(self):
        return self._installed


def test_model_check_requires_exact_tag():
    # Previously "qwen3:8b" was considered available when only "qwen3:1.7b"
    # was installed, and the chat request then failed.
    assert not _FakeOllama("qwen3:8b", ["qwen3:1.7b"]).is_available()
    assert _FakeOllama("qwen3:1.7b", ["qwen3:1.7b"]).is_available()
    assert _FakeOllama("llama3", ["llama3:latest"]).is_available()
    try:
        _FakeOllama("qwen3:8b", ["qwen3:1.7b"]).check_available()
    except OllamaModelNotFoundError as e:
        assert "qwen3:1.7b" in str(e)
    else:
        raise AssertionError("expected OllamaModelNotFoundError")


def test_tiny_limit_still_keeps_part_of_top_result():
    context, included = select_context([_result(0, 1000)], max_chars=150)
    assert context and len(context) <= 150
    assert len(included) == 1


def test_registry_model_names_with_port():
    assert _FakeOllama(
        "registry.local:5000/qwen", ["registry.local:5000/qwen:latest"]
    ).is_available()


def test_context_shows_python_names_and_the_called_implementation():
    wrapper = _result(0, 10)
    wrapper.python_names = ["GetSSSR"]
    wrapper.calls = Chunk(
        id="impl",
        file_path="Code/GraphMol/FindRings.cpp",
        language="C++",
        symbol_name="MolOps::findSSSR",
        start_line=790,
        end_line=820,
        content="int findSSSR() {}",
    )
    plain = _result(1, 10)

    context = build_context([wrapper, plain])

    assert "Python:\nGetSSSR\n" in context
    assert "Calls:\nMolOps::findSSSR (Code/GraphMol/FindRings.cpp:790-820)\n" in context
    assert context.count("Python:") == 1
    assert describe_pair(plain) == []


def test_a_cut_that_ends_before_the_code_shows_no_source():
    # Only part of the header fits: the model sees none of the code, so the
    # result is neither listed as a source nor counted for citations.
    result = _result(0, 1000)
    result.chunk.file_path = "Code/" + "d/" * 60 + "f0.cpp"
    context, included = select_context([result], max_chars=150)
    assert context and len(context) <= 150
    assert "Content:" not in context
    assert included == []


def test_ollama_client_creation_errors_are_request_errors():
    class _Broken(OllamaClient):
        def _client(self):
            raise ValueError("Invalid host")

    try:
        _Broken("qwen3:1.7b").ask("q", "c")
    except OllamaRequestError as e:
        assert "Invalid host" in str(e)
    else:
        raise AssertionError("expected OllamaRequestError")


STREAMED = (
    "<think>\nThe user asks about <rings>.\n</think>\n\n"
    "İİİİ Rings are found by `findSSSR` <b>here</b>. <ThInK>x</tHiNk>Done.\n\n"
    "<think>cut off"
)


@pytest.mark.parametrize("cut", range(len(STREAMED) + 1))
def test_think_filter_matches_strip_thinking_wherever_the_text_is_split(cut):
    visible = ThinkFilter()
    shown = visible.feed(STREAMED[:cut]) + visible.feed(STREAMED[cut:]) + visible.flush()
    assert shown == strip_thinking(STREAMED)


def test_think_filter_one_character_at_a_time():
    visible = ThinkFilter()
    shown = "".join(visible.feed(c) for c in STREAMED) + visible.flush()
    assert shown == strip_thinking(STREAMED)


def test_think_filter_hides_an_unclosed_think_block():
    visible = ThinkFilter()
    assert visible.feed("Answer. <think>still thinking") + visible.flush() == "Answer."
    assert strip_thinking("Answer. <think>see [Code/X.cpp:1-5]") == "Answer."


def test_think_filter_holds_back_whitespace_until_text_follows():
    visible = ThinkFilter()
    assert visible.feed("Rings  ") == "Rings"
    assert visible.feed("\n") == ""
    assert visible.feed("are found.\n\n") == "  \nare found."
    assert visible.flush() == ""


class _StreamingClient:
    def __init__(self, parts, fail_after=None):
        self.parts, self.fail_after, self.calls = parts, fail_after, []
        self.closed = False

    def chat(self, model, messages, stream=False, **kwargs):
        self.calls.append(stream)

        def generate():
            try:
                for i, part in enumerate(self.parts):
                    if i == self.fail_after:
                        raise ConnectionError("Ollama stopped")
                    yield {"message": {"content": part}}
            finally:
                self.closed = True

        return generate()


def _ollama(fake):
    class _Fake(OllamaClient):
        def _client(self):
            return fake

    return _Fake("qwen3:1.7b")


def test_ask_streams_the_answer_without_thinking():
    fake = _StreamingClient(["<thi", "nk>hmm</th", "ink>\n\nRings ", "are found."])
    pieces = []

    answer = _ollama(fake).ask("q", "c", on_text=pieces.append)

    assert "".join(pieces) == answer == "Rings are found."
    assert fake.calls == [True]
    assert _ollama(fake).ask("q", "c") == answer  # without on_text too


def test_an_error_while_streaming_is_a_request_error():
    pieces = []
    with pytest.raises(OllamaRequestError, match="Ollama stopped"):
        _ollama(_StreamingClient(["Rings ", "are"], fail_after=1)).ask(
            "q", "c", on_text=pieces.append
        )
    assert pieces == ["Rings"]  # the space waits for the next word


def test_an_error_in_on_text_is_not_an_ollama_error():
    def broken_pipe(text):
        raise BrokenPipeError("closed")

    fake = _StreamingClient(["Rings ", "are ", "found."])
    with pytest.raises(BrokenPipeError):
        _ollama(fake).ask("q", "c", on_text=broken_pipe)
    assert fake.closed  # the stream is closed, so Ollama stops generating


def test_answer_question_shows_the_context_before_streaming():
    events = []

    class Search:
        def search(self, query, top_k, mode):
            return [_result(0, 100)]

    fake = _StreamingClient(["Rings ", "are found [f0.cpp:1-2]."])
    result = answer_question(
        "q",
        Search(),
        _ollama(fake),
        on_context=lambda context: events.append(("context", "[SOURCE 1]" in context)),
        on_text=lambda text: events.append(("text", text)),
    )

    assert events == [("context", True), ("text", "Rings"), ("text", " are found [f0.cpp:1-2].")]
    assert result.answer == "Rings are found [f0.cpp:1-2]."
    assert result.citations
