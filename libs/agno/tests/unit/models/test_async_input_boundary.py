from unittest.mock import AsyncMock

import pytest

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.metrics import ModelType
from agno.models.message import Message
from agno.models.response import ModelResponse, ToolExecution
from agno.run.agent import RunOutput
from agno.run.base import RunContext
from agno.tools import tool
from tests.unit.models.test_model_call_metrics import ScriptedModel, _tool_call, wait


def answer(text: str) -> ModelResponse:
    return ModelResponse(role="assistant", content=text)


async def run(agent: Agent, boundary, stream: bool) -> RunOutput:
    ctx = RunContext(run_id="r1", session_id="s1", async_input_boundary=boundary)
    result = agent.arun(
        "initial", run_context=ctx, run_id=ctx.run_id, session_id=ctx.session_id, stream=stream, yield_run_output=stream
    )
    if stream:
        return [event async for event in result][-1]
    return await result


@pytest.mark.parametrize("stream", [False, True])
async def test_receiving_input_during_final_output_continues_same_run(stream, monkeypatch):
    model = ScriptedModel([answer("first"), answer("last")])
    model.cache_response = True
    monkeypatch.setattr(model, "_get_model_cache_key", lambda *a, **kw: pytest.fail("dynamic input cannot use cache"))
    agent = Agent(model=model, telemetry=False)
    boundaries = []

    async def boundary(messages, *, final, run_response):
        assert run_response.run_id == "r1"
        boundaries.append((final, messages[-1].content))
        if final and messages[-1].content == "first":
            messages.append(Message(role="user", content="change direction"))
            return True
        return False

    result = await run(agent, boundary, stream)
    assert result.content == "last"
    assert [m.content for m in result.messages if m.role in ("user", "assistant")] == [
        "initial",
        "first",
        "change direction",
        "last",
    ]
    assert boundaries == [(False, "initial"), (True, "first"), (False, "change direction"), (True, "last")]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("checkpoint", ["runs", "tool-batch"])
async def test_boundary_after_completed_tools_preserves_receipts(stream, checkpoint):
    model = ScriptedModel([_tool_call(), answer("last")])
    agent = Agent(model=model, tools=[wait], telemetry=False, db=InMemoryDb(), checkpoint=checkpoint)
    boundaries = []

    async def boundary(messages, *, final, run_response):
        boundaries.append((final, messages[-1].role))
        if messages[-1].role == "user":
            run_response.tools = [ToolExecution(tool_call_id="previous")]
        if messages[-1].role == "tool":
            assert [t.tool_call_id for t in run_response.tools] == ["previous", "call-1"]
            messages.append(Message(role="user", content="additional input"))
            return True
        return False

    result = await run(agent, boundary, stream)
    assert boundaries == [(False, "user"), (False, "tool"), (True, "assistant")]
    assert [t.tool_call_id for t in result.tools] == ["previous", "call-1"]
    assert [m.role for m in result.messages][-4:] == ["assistant", "tool", "user", "assistant"]


@pytest.mark.parametrize("stream", [False, True])
async def test_paused_tool_never_reaches_final_boundary(stream):
    protected = tool(requires_confirmation=True)(wait)
    agent = Agent(model=ScriptedModel([_tool_call()]), tools=[protected], telemetry=False)
    boundary = AsyncMock(return_value=False)
    result = await run(agent, boundary, stream)
    assert result.is_paused
    boundary.assert_awaited_once()
    assert not boundary.await_args.kwargs["final"]


@pytest.mark.parametrize("stream", [False, True])
async def test_resumed_context_delivers_only_after_tool_result(stream):
    protected = tool(requires_confirmation=True)(wait)
    agent = Agent(model=ScriptedModel([_tool_call(), answer("done")]), tools=[protected], telemetry=False)
    paused = await run(agent, AsyncMock(return_value=False), stream)
    paused.active_requirements[0].confirm()
    boundaries = []

    async def boundary(messages, *, final, run_response):
        boundaries.append((final, messages[-1].role))
        if final:
            return False
        messages.append(Message(role="user", content="additional input"))
        return True

    ctx = RunContext(run_id="r1", session_id="s1", async_input_boundary=boundary)
    resumed = agent.acontinue_run(
        run_response=paused, requirements=paused.requirements, run_context=ctx, stream=stream, yield_run_output=stream
    )
    result = [event async for event in resumed][-1] if stream else await resumed
    assert result.content == "done"
    assert boundaries == [(False, "tool"), (True, "assistant")]
    assert [m.role for m in result.messages][-4:] == ["assistant", "tool", "user", "assistant"]


@pytest.mark.parametrize("stream", [False, True])
async def test_boundary_failure_prevents_model_call(stream):
    model = ScriptedModel([answer("unused")])
    ctx = RunContext(run_id="r1", session_id="s1", async_input_boundary=AsyncMock(side_effect=ValueError("lost lease")))
    kwargs = dict(messages=[Message(role="user", content="hi")], run_context=ctx, run_response=RunOutput(run_id="r1"))
    with pytest.raises(ValueError, match="lost lease"):
        if stream:
            async for _ in model.aresponse_stream(**kwargs):
                pytest.fail("provider started")
        else:
            await model.aresponse(**kwargs)
    assert len(model._responses) == 1


async def test_auxiliary_models_and_other_runs_cannot_consume_input():
    model = ScriptedModel([answer("summary"), answer("other")])
    boundary = AsyncMock(return_value=False)
    ctx = RunContext(run_id="r1", session_id="s1", async_input_boundary=boundary)
    model.model_type = ModelType.COMPRESSION_MODEL
    await model.aresponse(messages=[], run_context=ctx, run_response=RunOutput(run_id="r1"))
    model.model_type = ModelType.MODEL
    await model.aresponse(messages=[], run_context=ctx, run_response=RunOutput(run_id="r2"))
    boundary.assert_not_awaited()


async def test_partial_stream_retry_uses_original_snapshot():
    class RetryModel(ScriptedModel):
        async def ainvoke_stream(self, *args, **kwargs):
            response = self._responses.pop(0)
            yield response
            if response.content == "partial":
                raise RuntimeError("truncated")

        def _retry_stream_response(self, error, messages, assistant_message):
            return str(error) == "truncated"

    boundary = AsyncMock(return_value=False)
    agent = Agent(model=RetryModel([answer("partial"), answer("done")]), telemetry=False)
    result = await run(agent, boundary, stream=True)
    assert [m.content for m in result.messages if m.role == "assistant"] == ["partial", "done"]
    assert [call.kwargs["final"] for call in boundary.await_args_list] == [False, True]


@pytest.mark.parametrize("stream", [False, True])
async def test_input_applied_before_compression(stream):
    model = ScriptedModel([answer("ok")])
    observed = []

    async def boundary(messages, *, final, run_response):
        if final:
            return False
        messages.append(Message(role="user", content="update"))
        return True

    class Compression:
        compress_tool_results = True

        async def ashould_compress(self, messages, *args, **kwargs):
            observed.append(messages[-1].content)
            return False

    ctx = RunContext(run_id="r1", session_id="s1", async_input_boundary=boundary)
    kwargs = dict(
        messages=[Message(role="user", content="hi")],
        run_context=ctx,
        run_response=RunOutput(run_id="r1"),
        compression_manager=Compression(),
    )
    if stream:
        async for _ in model.aresponse_stream(**kwargs):
            pass
    else:
        await model.aresponse(**kwargs)
    assert observed == ["update"]
