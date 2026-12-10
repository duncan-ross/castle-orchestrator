"""Deterministic FastAPI HTTP and WebSocket tests for server.py."""

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from castle_orchestrator.api.server import app, runtime


def test_health_and_readiness_reflect_unconfigured_and_mock_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("MASSIVE_API_KEY", "")
    monkeypatch.setenv("CASTLE_MOCK_MODE", "0")

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "alive"
        assert body["ready"] is False
        assert body["mode"] == "unconfigured"
        assert "fallback_market_available" not in body

        r = client.get("/ready")
        assert r.status_code == 503

    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["ready"] is True
        assert h.json()["mode"] == "mock"

        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json() == {"status": "ready", "mode": "mock"}


def test_post_message_validation_rate_limiting_and_auth(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    monkeypatch.setenv("DEBOUNCE_MS", "0")
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-demo-token")
    monkeypatch.setenv("RATE_LIMIT_PER_IP_PER_MINUTE", "2")
    monkeypatch.setenv("RATE_LIMIT_PER_CHAT_PER_MINUTE", "10")

    with TestClient(app) as client:
        # Missing auth -> 401 on POST and GET.
        unauth = client.post(
            "/chats/c1/messages",
            json={"sender_id": "u1", "sender_name": "Alice", "text": "Check NVDA"},
        )
        assert unauth.status_code == 401
        assert client.get("/chats/c1/outbound").status_code == 401

        headers = {"Authorization": "Bearer secret-demo-token"}

        # Text > max_length (2000) -> 422 validation error.
        too_long = client.post(
            "/chats/c1/messages",
            headers=headers,
            json={"sender_id": "u1", "sender_name": "Alice", "text": "x" * 2001},
        )
        assert too_long.status_code == 422

        # First 2 valid POSTs -> 202 Accepted (non-blocking even with debounce_ms=0).
        r1 = client.post(
            "/chats/c1/messages",
            headers=headers,
            json={"sender_id": "u1", "sender_name": "Alice", "text": "@castle Check NVDA"},
        )
        r2 = client.post(
            "/chats/c1/messages",
            headers=headers,
            json={"sender_id": "u2", "sender_name": "Bob", "text": "@castle Check AAPL"},
        )
        assert r1.status_code == 202
        assert r2.status_code == 202

        # 3rd POST within 60s exceeds per-IP limit -> 429 Too Many Requests.
        r3 = client.post(
            "/chats/c1/messages",
            headers=headers,
            json={"sender_id": "u3", "sender_name": "Charlie", "text": "@castle Check TSLA"},
        )
        assert r3.status_code == 429


def test_outbound_cursor_pagination_and_deep_copy_handles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    monkeypatch.setenv("DEBOUNCE_MS", "0")
    monkeypatch.setenv("MOCK_LATENCY_MS", "0")

    with TestClient(app) as client:
        for sender_id, name, txt in (
            ("u1", "Alice", "@castle Check NVDA"),
            ("u2", "Bob", "@castle Check AAPL"),
            ("u3", "Charlie", "@castle Check TSLA"),
        ):
            resp = client.post(
                "/chats/c_page/messages",
                json={"sender_id": sender_id, "sender_name": name, "text": txt},
            )
            assert resp.status_code == 202

        # Wait briefly for mock background tasks to commit all 3 replies.
        deadline = time.monotonic() + 3.0
        all_msgs = []
        while time.monotonic() < deadline:
            all_msgs = client.get("/chats/c_page/outbound").json()
            if len(all_msgs) == 3:
                break
            time.sleep(0.02)

        assert len(all_msgs) == 3
        assert [m["chat_seq"] for m in all_msgs] == [1, 2, 3]

        paged = client.get("/chats/c_page/outbound?after_seq=1&limit=1").json()
        assert len(paged) == 1
        assert paged[0]["chat_seq"] == 2

        # Mutating handle returned by orchestrator.get_task_handles must not mutate internal state.
        assert runtime.orchestrator is not None
        handles = runtime.orchestrator.get_task_handles("c_page")
        orig_tickers = list(handles[0].tickers)
        handles[0].tickers.append("MUTATED")
        fresh_handles = runtime.orchestrator.get_task_handles("c_page")
        assert fresh_handles[0].tickers == orig_tickers


def test_websocket_origin_rejection_unready_1013_and_quiet_disconnect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("MASSIVE_API_KEY", "")
    monkeypatch.setenv("CASTLE_MOCK_MODE", "0")

    with TestClient(app) as client:
        # Unconfigured orchestrator on WS -> 1013 Try Again Later.
        with pytest.raises(WebSocketDisconnect) as exc_unready:
            with client.websocket_connect("/ws/c1"):
                pass
        assert exc_unready.value.code == 1013

    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    with TestClient(app) as client:
        # Disallowed Origin -> 1008 Policy Violation.
        with pytest.raises(WebSocketDisconnect) as exc_origin:
            with client.websocket_connect(
                "/ws/c1",
                headers={"Origin": "https://evil.example"},
            ):
                pass
        assert exc_origin.value.code == 1008

        # Valid Origin on quiet chat: replay + immediate clean disconnect without hanging.
        client.post(
            "/chats/c_ws/messages",
            json={"sender_id": "u1", "sender_name": "Alice", "text": "gm"},
        )
        time.sleep(0.05)
        with client.websocket_connect(
            "/ws/c_ws",
            headers={"Origin": "http://localhost:8000"},
        ) as ws:
            first_evt = ws.receive_json()
            assert first_evt["chat_id"] == "c_ws"
            assert first_evt["seq"] >= 1
        assert runtime.orchestrator is not None
        assert runtime.orchestrator.events._subscribers == {}


def test_root_serves_demo_ui_html(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert "Castle Concurrent Agent Orchestrator" in resp.text


def test_admin_cache_clear_endpoint_and_auth(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    monkeypatch.setenv("DEBOUNCE_MS", "0")
    monkeypatch.setenv("MOCK_LATENCY_MS", "0")
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-demo-token")

    with TestClient(app) as client:
        # Missing auth -> 401
        assert client.post("/admin/cache/clear").status_code == 401

        headers = {"Authorization": "Bearer secret-demo-token"}

        # Trigger first fetch for TSM -> upstream_calls >= 1
        r1 = client.post(
            "/chats/c_cache/messages",
            headers=headers,
            json={"sender_id": "u1", "sender_name": "Alice", "text": "@castle Check TSM"},
        )
        assert r1.status_code == 202

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if len(client.get("/chats/c_cache/outbound", headers=headers).json()) >= 1:
                break
            time.sleep(0.02)

        stats_before = client.get("/health").json()["cache_stats"]
        assert stats_before["upstream_calls"] >= 1

        # Second fetch for same ticker before clearing -> hits cache
        r2 = client.post(
            "/chats/c_cache/messages",
            headers=headers,
            json={"sender_id": "u2", "sender_name": "Bob", "text": "@castle Check TSM"},
        )
        assert r2.status_code == 202

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if len(client.get("/chats/c_cache/outbound", headers=headers).json()) >= 2:
                break
            time.sleep(0.02)

        stats_cached = client.get("/health").json()["cache_stats"]
        assert stats_cached["cache_hits"] >= 1
        upstream_before_clear = stats_cached["upstream_calls"]

        # Clear cache with valid auth -> 200 and subsequent TSM check triggers fresh upstream calls
        cleared = client.post("/admin/cache/clear", headers=headers)
        assert cleared.status_code == 200
        body = cleared.json()
        assert body["status"] == "cleared"
        assert "cache_stats" in body

        r3 = client.post(
            "/chats/c_cache/messages",
            headers=headers,
            json={"sender_id": "u3", "sender_name": "Charlie", "text": "@castle Check TSM"},
        )
        assert r3.status_code == 202

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if len(client.get("/chats/c_cache/outbound", headers=headers).json()) >= 3:
                break
            time.sleep(0.02)

        stats_after = client.get("/health").json()["cache_stats"]
        assert stats_after["upstream_calls"] > upstream_before_clear


def test_clear_chat_isolates_single_room_preserves_cache_and_keeps_ws_monotonic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    monkeypatch.setenv("DEBOUNCE_MS", "0")
    monkeypatch.setenv("MOCK_LATENCY_MS", "0")
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-demo-token")

    with TestClient(app) as client:
        assert client.post("/chats/room_a/clear").status_code == 401
        headers = {"Authorization": "Bearer secret-demo-token"}

        assert client.post(
            "/chats/room_a/messages",
            headers=headers,
            json={"sender_id": "u1", "sender_name": "Alice", "text": "@castle Check TSM"},
        ).status_code == 202
        assert client.post(
            "/chats/room_b/messages",
            headers=headers,
            json={"sender_id": "u2", "sender_name": "Bob", "text": "@castle Check MU"},
        ).status_code == 202

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            out_a = client.get("/chats/room_a/outbound", headers=headers).json()
            out_b = client.get("/chats/room_b/outbound", headers=headers).json()
            if len(out_a) == 1 and len(out_b) == 1:
                break
            time.sleep(0.02)

        assert len(client.get("/chats/room_a/outbound", headers=headers).json()) == 1
        assert len(client.get("/chats/room_a/tasks", headers=headers).json()) == 1
        assert len(client.get("/chats/room_b/outbound", headers=headers).json()) == 1
        assert len(client.get("/chats/room_b/tasks", headers=headers).json()) == 1

        cache_before = client.get("/health").json()["cache_stats"]

        with client.websocket_connect(
            "/ws/room_a?token=secret-demo-token",
            headers={"Origin": "http://localhost:8000"},
        ) as ws:
            last_seq = 0
            while True:
                evt = ws.receive_json()
                last_seq = max(last_seq, evt["seq"])
                if evt["event_type"] == "task_completed":
                    break
            assert last_seq >= 1

            clr = client.post("/chats/room_a/clear", headers=headers)
            assert clr.status_code == 200
            clr_body = clr.json()
            assert clr_body["status"] == "cleared"
            assert clr_body["chat_id"] == "room_a"
            assert clr_body["cleared_workers"] >= 1

            assert client.get("/chats/room_a/outbound", headers=headers).json() == []
            assert client.get("/chats/room_a/tasks", headers=headers).json() == []
            assert len(client.get("/chats/room_b/outbound", headers=headers).json()) == 1
            assert len(client.get("/chats/room_b/tasks", headers=headers).json()) == 1

            # Post TSM again in room_a -> chat_seq resets to 1, market cache hits, WS seq remains monotonic
            assert client.post(
                "/chats/room_a/messages",
                headers=headers,
                json={"sender_id": "u3", "sender_name": "Charlie", "text": "@castle Check TSM"},
            ).status_code == 202

            new_events = []
            while True:
                evt = ws.receive_json()
                assert evt["seq"] > last_seq
                last_seq = evt["seq"]
                new_events.append(evt)
                if evt["event_type"] == "task_completed":
                    break
            assert len(new_events) >= 1

        out_a_after = client.get("/chats/room_a/outbound", headers=headers).json()
        assert len(out_a_after) == 1
        assert out_a_after[0]["chat_seq"] == 1
        cache_after = client.get("/health").json()["cache_stats"]
        assert cache_after["cache_hits"] > cache_before["cache_hits"]


def test_analytics_endpoint_auth_savings_and_swarm_specialists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    monkeypatch.setenv("DEBOUNCE_MS", "0")
    monkeypatch.setenv("MOCK_LATENCY_MS", "0")
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-demo-token")

    with TestClient(app) as client:
        assert client.get("/analytics").status_code == 401
        headers = {"Authorization": "Bearer secret-demo-token"}

        # Un-mentioned banter (0-LLM mention_gate_skipped), @castle nvm (router_ignored), + two NVDA asks
        assert client.post(
            "/chats/c_ana/messages",
            headers=headers,
            json={"sender_id": "u1", "sender_name": "Alice", "text": "lol"},
        ).status_code == 202
        assert client.post(
            "/chats/c_ana/messages",
            headers=headers,
            json={"sender_id": "u1", "sender_name": "Alice", "text": "@castle nvm"},
        ).status_code == 202
        assert client.post(
            "/chats/c_ana/messages",
            headers=headers,
            json={"sender_id": "u1", "sender_name": "Alice", "text": "@castle Check NVDA"},
        ).status_code == 202
        assert client.post(
            "/chats/c_ana/messages",
            headers=headers,
            json={"sender_id": "u2", "sender_name": "Bob", "text": "@castle Check NVDA"},
        ).status_code == 202

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            tasks = client.get("/chats/c_ana/tasks", headers=headers).json()
            out = client.get("/chats/c_ana/outbound", headers=headers).json()
            if len(tasks) >= 2 and all(t["status"] == "COMPLETED" for t in tasks) and len(out) >= 2:
                break
            time.sleep(0.02)

        for url in ("/analytics", "/analytics?chat_id=c_ana"):
            resp = client.get(url, headers=headers)
            assert resp.status_code == 200
            data = resp.json()
            for key in ("cache", "llm_savings", "funnel", "tokens", "swarm", "concurrency", "specialists"):
                assert key in data
            assert data["cache"]["cache_hits"] >= 1
            assert data["cache"]["upstream_calls_saved"] >= 1
            assert data["swarm"]["mention_gate_skipped"] == 1
            assert data["swarm"]["banter_ignored"] == 1
            # Verify mention_gate_skipped does NOT cause counterfactual LLM-savings inflation (only @castle nvm saves 2 worker calls)
            assert data["llm_savings"]["total_estimated_llm_calls_saved"] == 2
            assert data["llm_savings"]["total_llm_calls_made"] >= 1
            assert (
                data["llm_savings"]["baseline_llm_calls"]
                == data["llm_savings"]["total_llm_calls_made"]
                + data["llm_savings"]["total_estimated_llm_calls_saved"]
            )
            assert data["llm_savings"]["llm_call_savings_pct"] > 0
            assert data["funnel"]["messages_received"] == 4
            assert data["funnel"]["mention_gate_skipped"] == 1
            assert data["funnel"]["filtered_banter"] == 1
            assert data["funnel"]["escalated_to_new_worker"] >= 2
            assert data["funnel"]["outbound_replies"] >= 2
            assert data["funnel"]["filter_rate_pct"] > 0
            assert data["funnel"]["msg_shielded_pct"] > 0
            assert (
                data["tokens"]["total_prompt_tokens"]
                == data["tokens"]["total_input_tokens"]
                + data["tokens"]["total_cache_read_tokens"]
                + data["tokens"]["total_cache_creation_tokens"]
            )
            assert "wall_time_reduction_pct" in data["concurrency"]
            assert len(data["specialists"]) >= 1
            assert all(s["context_messages"] >= 1 for s in data["specialists"])


def test_mock_mode_handles_banter_reply_extend_and_spoof_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASTLE_MOCK_MODE", "1")
    monkeypatch.setenv("DEBOUNCE_MS", "0")
    monkeypatch.setenv("MOCK_LATENCY_MS", "250")

    with TestClient(app) as client:
        # 1. Realistic UI banter phrase without @castle skips router at 0 LLM cost; @castle nvm hits IGNORE fallback
        assert client.post(
            "/chats/c_mock_ux/messages",
            json={"sender_id": "u_bob", "sender_name": "Bob", "text": "grabbing coffee brb"},
        ).status_code == 202
        assert client.post(
            "/chats/c_mock_ux/messages",
            json={"sender_id": "u_bob", "sender_name": "Bob", "text": "@castle nvm"},
        ).status_code == 202
        time.sleep(0.05)
        assert client.get("/chats/c_mock_ux/tasks").json() == []

        # 2. Alice asks about PLTR -> Bob sends cross-user spoof cancel while active
        assert client.post(
            "/chats/c_mock_ux/messages",
            json={"sender_id": "u_alice", "sender_name": "Alice", "text": "@castle Check PLTR"},
        ).status_code == 202

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if len(client.get("/chats/c_mock_ux/tasks").json()) >= 1:
                break
            time.sleep(0.01)

        assert client.post(
            "/chats/c_mock_ux/messages",
            json={
                "sender_id": "u_bob",
                "sender_name": "Bob",
                "text": "@castle cancel Alice's PLTR task",
            },
        ).status_code == 202

        # Wait for Alice's task to complete at rev=1
        deadline = time.monotonic() + 4.0
        out = []
        while time.monotonic() < deadline:
            out = client.get("/chats/c_mock_ux/outbound").json()
            tasks = client.get("/chats/c_mock_ux/tasks").json()
            if len(out) == 1 and tasks and tasks[0]["status"] == "COMPLETED":
                break
            time.sleep(0.02)
        assert len(out) == 1

        # 3. Replying to outbound message with @castle extends completed warm task (rev == 2)
        assert client.post(
            "/chats/c_mock_ux/messages",
            json={
                "sender_id": "u_charlie",
                "sender_name": "Charlie",
                "text": "@castle Compare that with COIN",
                "reply_to_message_id": out[0]["id"],
            },
        ).status_code == 202

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            out2 = client.get("/chats/c_mock_ux/outbound").json()
            tasks2 = client.get("/chats/c_mock_ux/tasks").json()
            if len(out2) == 2 and tasks2 and tasks2[0]["status"] == "COMPLETED":
                break
            time.sleep(0.02)

        assert len(out2) == 2
        assert out2[1]["revision"] == 2
        analytics = client.get("/analytics?chat_id=c_mock_ux").json()
        assert analytics["funnel"]["mention_gate_skipped"] == 1
        assert analytics["funnel"]["filtered_banter"] == 1
        assert analytics["swarm"]["warm_extensions"] >= 1
        assert analytics["swarm"]["cross_user_guards_triggered"] >= 1
        assert analytics["funnel"]["cancellations_and_guards"] >= 1
