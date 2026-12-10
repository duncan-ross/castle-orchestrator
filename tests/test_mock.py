"""Deterministic tests for ScriptedLLMClient and FakeMarketDataClient guarantees."""

import pytest

from castle_orchestrator.models import ChatMessage, RouterAction, RouterActionType, RouterDecision
from castle_orchestrator.providers.base import LLMTurnResponse
from castle_orchestrator.providers.mock import (
    FakeMarketDataClient,
    ScriptedLLMClient,
    _extract_demo_tickers,
    build_demo_mock_llm,
    strip_bot_mention,
)


async def test_demo_mock_strips_bot_mention_and_never_extracts_castle_as_ticker() -> None:
    assert strip_bot_mention("@castle, check NVDA and $AMD") == "check NVDA and $AMD"
    assert strip_bot_mention("Hey @CASTLE: what did AAPL close at?") == "Hey : what did AAPL close at?"
    # Even if a custom short mention (@nvda / @cstl) is used, it is stripped and never mistaken for a ticker.
    assert _extract_demo_tickers("@CASTLE compare $NVDA and AMD") == ["NVDA", "AMD"]
    assert _extract_demo_tickers("@cstl check AAPL", bot_mention="@cstl") == ["AAPL"]
    assert "CASTLE" not in _extract_demo_tickers("@CASTLE CASTLE NVDA")

    demo_llm = build_demo_mock_llm()
    nvm_dec = await demo_llm.route_message(
        ChatMessage(id="m_nvm", chat_id="c1", sender_id="u1", sender_name="Alice", text="@castle nvm"),
        [],
        [],
    )
    assert nvm_dec.actions[0].action == RouterActionType.IGNORE

    ping_dec = await demo_llm.route_message(
        ChatMessage(id="m_ping", chat_id="c1", sender_id="u1", sender_name="Alice", text="@CASTLE are you online?"),
        [],
        [],
    )
    assert ping_dec.actions[0].action == RouterActionType.DIRECT_REPLY

    ask_dec = await demo_llm.route_message(
        ChatMessage(id="m_ask", chat_id="c1", sender_id="u1", sender_name="Alice", text="@CASTLE check TSM and MU"),
        [],
        [],
    )
    assert ask_dec.actions[0].action == RouterActionType.NEW_TASK
    assert ask_dec.actions[0].tickers == ["TSM", "MU"]


async def test_scripted_llm_deep_copies_recorded_messages_and_handles() -> None:
    llm = ScriptedLLMClient(
        lambda _m, _r, _h: RouterDecision(
            actions=[RouterAction(action=RouterActionType.IGNORE, reason="ok")]
        ),
        lambda _s, _msgs, _t: LLMTurnResponse(text="ok"),
    )

    messages: list[dict[str, object]] = [
        {"role": "user", "content": [{"type": "text", "text": "initial"}]}
    ]
    await llm.worker_step("sys", messages, [])

    # Simulate in-place mutation of inner list like TaskWorker._append_user_text does.
    inner = messages[0]["content"]
    assert isinstance(inner, list)
    inner.append({"type": "text", "text": "later amendment"})

    recorded_inner = llm.worker_calls[0]["messages"][0]["content"]
    assert len(recorded_inner) == 1
    assert recorded_inner[0]["text"] == "initial"


async def test_fake_market_tracks_parameterized_call_counts_and_injects_failures() -> None:
    market = FakeMarketDataClient(
        failures={"get_news:TSLA": RuntimeError("Simulated 429")}
    )

    await market.get_daily_bars("NVDA", days=30)
    await market.get_daily_bars("NVDA", days=60)
    await market.get_news("NVDA", limit=5)
    await market.get_news("NVDA", limit=10)

    assert market.call_counts["get_daily_bars:NVDA:30"] == 1
    assert market.call_counts["get_daily_bars:NVDA:60"] == 1
    assert market.call_counts["get_news:NVDA:5"] == 1
    assert market.call_counts["get_news:NVDA:10"] == 1

    with pytest.raises(RuntimeError, match="Simulated 429"):
        await market.get_news("TSLA", limit=5)
    assert market.call_counts["get_news:TSLA:5"] == 1
    # Verify ChatMessage model copy safety in route_calls too.
    llm = ScriptedLLMClient(
        lambda _m, _r, _h: RouterDecision(
            actions=[RouterAction(action=RouterActionType.IGNORE, reason="ok")]
        ),
        lambda _s, _msgs, _t: LLMTurnResponse(text="ok"),
    )
    msg = ChatMessage(id="m1", chat_id="c1", sender_id="u1", sender_name="Alice", text="hi")
    await llm.route_message(msg, [], [])
    msg.text = "mutated"
    assert llm.route_calls[0][0].text == "hi"
