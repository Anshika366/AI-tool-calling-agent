from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from google.genai import types

from agent import MAX_TOOL_CALLS, resume_after_confirmation, run_agent_turn


def _make_fc_response(calls: list[tuple[str, dict]]):
    parts = [types.Part(function_call=types.FunctionCall(name=n, args=a)) for n, a in calls]
    content = types.Content(role="model", parts=parts)
    candidate = SimpleNamespace(content=content)
    return SimpleNamespace(candidates=[candidate], text=None)


def _make_text_response(text: str):
    part = types.Part.from_text(text=text)
    content = types.Content(role="model", parts=[part])
    candidate = SimpleNamespace(content=content)
    return SimpleNamespace(candidates=[candidate], text=text)


def test_multi_step_two_different_tools():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response([("get_weather", {"city": "Pune"})]),
        _make_fc_response([("notes_manager", {"operation": "add", "content": "Carry an umbrella"})]),
        _make_text_response("It is raining in Pune, so I added a reminder to carry an umbrella."),
    ]
    history = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text="What's the weather in Pune, and add a reminder if it rains?")],
        )
    ]

    with patch(
        "agent.execute_tool",
        side_effect=[
            {"status": "success", "city": "Pune", "condition": "Moderate rain"},
            {"status": "success", "operation": "add", "note": {"id": 1, "content": "Carry an umbrella"}},
        ],
    ):
        outcome = run_agent_turn(history, client=mock_client)

    assert outcome["status"] == "done"
    assert len(outcome["activity"]) == 2
    assert outcome["activity"][0]["tool"] == "get_weather"
    assert outcome["activity"][1]["tool"] == "notes_manager"


def test_max_tool_calls_limit_with_multiple_calls_in_one_response():
    mock_client = MagicMock()
    # 6 calls in a single response exceeds MAX_TOOL_CALLS (5); 2nd call synthesizes final answer without tools
    six_calls = [("calculator", {"expression": f"{i} + 1"}) for i in range(6)]
    mock_client.models.generate_content.side_effect = [
        _make_fc_response(six_calls),
        _make_text_response("Calculated the first 5 expressions; the 6th was skipped due to the limit."),
    ]

    history = [types.Content(role="user", parts=[types.Part.from_text(text="Compute 6 things")])]
    outcome = run_agent_turn(history, client=mock_client)

    assert outcome["status"] == "done"
    assert "first 5" in outcome["response"].lower()
    assert len(outcome["activity"]) == 6
    assert outcome["activity"][4]["result"]["status"] == "success"
    assert outcome["activity"][5]["result"]["status"] == "error"

    # Verify history remains valid: last turn has 6 function_responses matching the 6 function_calls
    last_turn = outcome["history"][-1]
    assert last_turn.role == "user"
    assert len(last_turn.parts) == 6
    assert all(p.function_response is not None for p in last_turn.parts)


def test_delete_confirmation_confirm_and_cancel():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response([("notes_manager", {"operation": "delete", "note_id": 1})]),
        _make_text_response("Note 1 has been deleted."),
    ]
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Delete note 1")])]
    paused = run_agent_turn(history, client=mock_client)

    assert paused["status"] == "needs_confirmation"

    with patch("agent.execute_tool", return_value={"status": "success", "operation": "delete"}) as mock_exec:
        resumed = resume_after_confirmation(paused, confirmed=True, client=mock_client)
        assert resumed["status"] == "done"
        assert "deleted" in resumed["response"].lower()
        mock_exec.assert_called_once_with("notes_manager", {"operation": "delete", "note_id": 1})


def test_multiple_destructive_calls_require_separate_confirmations():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response([
            ("notes_manager", {"operation": "delete", "note_id": 1}),
            ("notes_manager", {"operation": "delete", "note_id": 2}),
        ]),
        _make_text_response("Processed both deletions."),
    ]
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Delete notes 1 and 2")])]

    paused_1 = run_agent_turn(history, client=mock_client)
    assert paused_1["status"] == "needs_confirmation"
    assert paused_1["pending_call"]["args"]["note_id"] == 1

    with patch("agent.execute_tool", return_value={"status": "success", "operation": "delete"}):
        paused_2 = resume_after_confirmation(paused_1, confirmed=True, client=mock_client)
        assert paused_2["status"] == "needs_confirmation"
        assert paused_2["pending_call"]["args"]["note_id"] == 2

        with patch("agent.log_tool_execution"):
            final = resume_after_confirmation(paused_2, confirmed=False, client=mock_client)
            assert final["status"] == "done"
            assert len(final["activity"]) == 2
            assert final["activity"][0]["result"]["status"] == "success"
            assert final["activity"][1]["result"]["status"] == "cancelled"


def test_duplicate_and_similar_web_search_blocked_and_synthesized():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response([("web_search", {"query": "latest python release version"})]),
        _make_fc_response([("web_search", {"query": "latest python release version"})]),
        _make_fc_response([("web_search", {"query": "python latest release version"})]),
        _make_text_response("I could not verify the exact version, see https://www.python.org/downloads/."),
    ]
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Latest Python version?")])]

    with (
        patch(
            "agent.execute_tool",
            return_value={
                "status": "success",
                "query": "latest python release version",
                "results": [{"title": "Python.org", "url": "https://www.python.org/downloads/", "snippet": "Downloads"}],
            },
        ) as mock_exec,
        patch("agent.log_tool_execution") as mock_log,
    ):
        outcome = run_agent_turn(history, client=mock_client)

    assert outcome["status"] == "done"
    assert "python.org" in outcome["response"].lower()
    assert mock_exec.call_count == 1
    assert mock_log.call_count == 2  # 2 blocked duplicate/similar queries logged
    assert outcome["activity"][1]["result"]["status"] == "error"
    assert outcome["activity"][2]["result"]["status"] == "error"


def test_web_search_budget_exhausted_produces_final_response():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response([("web_search", {"query": "python 3.14 release"})]),
        _make_fc_response([("web_search", {"query": "pep 745 schedule"})]),
        _make_fc_response([("web_search", {"query": "cpython github tags"})]),
        _make_text_response("Based on the searches, here is what I found on python.org."),
    ]
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Search python 3.14")])]

    with (
        patch(
            "agent.execute_tool",
            return_value={"status": "error", "message": "No search results found"},
        ) as mock_exec,
        patch("agent.log_tool_execution") as mock_log,
    ):
        outcome = run_agent_turn(history, client=mock_client)

    assert outcome["status"] == "done"
    assert "python.org" in outcome["response"].lower()
    assert mock_exec.call_count == 2  # MAX_WEB_SEARCH_CALLS = 2
    assert mock_log.call_count == 1  # 3rd search blocked and logged
    assert "limit reached" in outcome["activity"][2]["result"]["message"].lower()


def test_empty_web_search_does_not_claim_unverified_version():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response([("web_search", {"query": "latest stable python release"})]),
        _make_text_response(
            "I could not verify the exact latest stable Python version from the search results. "
            "Please check the official downloads page: https://www.python.org/downloads/"
        ),
    ]
    history = [types.Content(role="user", parts=[types.Part.from_text(text="What is the latest Python version?")])]

    with patch(
        "agent.execute_tool",
        return_value={
            "status": "error",
            "query": "latest stable python release",
            "results": [],
            "message": "No search results found for query: latest stable python release",
        },
    ):
        outcome = run_agent_turn(history, client=mock_client)

    assert outcome["status"] == "done"
    assert "could not verify" in outcome["response"].lower()
    assert "https://www.python.org/downloads/" in outcome["response"]
    assert "3.15" not in outcome["response"]


def test_blocked_and_invalid_calls_count_toward_max_tool_calls():
    mock_client = MagicMock()
    # 1 valid search, 2 blocked duplicate searches, 1 invalid/unknown tool, 1 valid calc = 5 attempts
    # 6th attempt (calculator) must be blocked by MAX_TOOL_CALLS = 5
    mock_client.models.generate_content.return_value = _make_fc_response([
        ("web_search", {"query": "python"}),
        ("web_search", {"query": "python"}),
        ("web_search", {"query": "python"}),
        ("unknown_tool", {"x": 1}),
        ("calculator", {"expression": "1 + 1"}),
        ("calculator", {"expression": "2 + 2"}),
    ])
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Run 6 attempts")])]

    with patch("agent.log_tool_execution"):
        outcome = run_agent_turn(history, client=mock_client)

    assert outcome["status"] == "done"
    assert str(MAX_TOOL_CALLS) in outcome["response"]
    assert len(outcome["activity"]) == 6
    assert outcome["activity"][4]["result"]["status"] == "success"
    assert outcome["activity"][5]["result"]["status"] == "error"
    assert "limit reached" in outcome["activity"][5]["result"]["message"].lower()


def test_web_search_state_preserved_across_delete_confirmation_and_cancel():
    mock_client = MagicMock()
    # Confirm path: 1 search -> delete (pause) -> duplicate search (blocked) + 2nd search -> 3rd search (blocked) -> final
    mock_client.models.generate_content.side_effect = [
        _make_fc_response([
            ("web_search", {"query": "python release"}),
            ("notes_manager", {"operation": "delete", "note_id": 1}),
        ]),
        _make_fc_response([
            ("web_search", {"query": "python release"}),
            ("web_search", {"query": "pep 745"}),
            ("web_search", {"query": "cpython tags"}),
        ]),
        _make_text_response("Done after confirmation."),
    ]
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Search and delete")])]

    with patch("agent.execute_tool", return_value={"status": "success"}):
        paused = run_agent_turn(history, client=mock_client)
        assert paused["status"] == "needs_confirmation"
        assert paused["search_queries"] == ["python release"]

        with patch("agent.log_tool_execution"):
            resumed = resume_after_confirmation(paused, confirmed=True, client=mock_client)

    assert resumed["status"] == "done"
    # Activity: 1st search, delete, dup search (blocked), 2nd search, 3rd search (blocked)
    assert len(resumed["activity"]) == 5
    assert resumed["activity"][2]["result"]["status"] == "error"
    assert "duplicate" in resumed["activity"][2]["result"]["message"].lower()
    assert resumed["activity"][4]["result"]["status"] == "error"
    assert "limit reached" in resumed["activity"][4]["result"]["message"].lower()

    # Cancel path: 1 search -> delete (pause) -> cancel -> duplicate search still blocked
    mock_client_cancel = MagicMock()
    mock_client_cancel.models.generate_content.side_effect = [
        _make_fc_response([
            ("web_search", {"query": "python release"}),
            ("notes_manager", {"operation": "delete", "note_id": 1}),
        ]),
        _make_fc_response([("web_search", {"query": "python release"})]),
        _make_text_response("Cancelled and done."),
    ]
    history_cancel = [types.Content(role="user", parts=[types.Part.from_text(text="Search and delete")])]

    with patch("agent.execute_tool", return_value={"status": "success"}):
        paused_c = run_agent_turn(history_cancel, client=mock_client_cancel)
        assert paused_c["status"] == "needs_confirmation"
        with patch("agent.log_tool_execution"):
            resumed_c = resume_after_confirmation(paused_c, confirmed=False, client=mock_client_cancel)

    assert resumed_c["status"] == "done"
    assert resumed_c["activity"][2]["result"]["status"] == "error"
    assert "duplicate" in resumed_c["activity"][2]["result"]["message"].lower()


def test_api_error_sanitized_and_empty_responses_handled(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-test-key-999")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError(
        "Auth failed with secret-test-key-999"
    )
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Hi")])]

    with patch("agent.log_tool_execution") as mock_log:
        err_outcome = run_agent_turn(history, client=mock_client)

    assert err_outcome["status"] == "error"
    assert "secret-test-key-999" not in err_outcome["response"]
    assert "unable to reach the gemini api" in err_outcome["response"].lower()
    logged_msg = mock_log.call_args[0][2]["message"]
    assert "secret-test-key-999" not in logged_msg
    assert "[REDACTED]" in logged_msg

    # Empty candidates
    mock_client.models.generate_content.side_effect = None
    mock_client.models.generate_content.return_value = SimpleNamespace(candidates=[], text="")
    empty_1 = run_agent_turn(list(history), client=mock_client)
    assert empty_1["status"] == "error"
    assert "empty response" in empty_1["response"].lower()

    # Candidate with no parts and empty text
    mock_client.models.generate_content.return_value = SimpleNamespace(
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
        text="",
    )
    empty_2 = run_agent_turn(list(history), client=mock_client)
    assert empty_2["status"] == "error"
    assert "empty response" in empty_2["response"].lower()


def test_finalization_has_no_tools_and_handles_fc_or_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-123")
    mock_client = MagicMock()
    six_calls = [("calculator", {"expression": f"{i} + 1"}) for i in range(6)]

    # Case 1: Finalization returns a function_call instead of text -> never executed, safe fallback
    mock_client.models.generate_content.side_effect = [
        _make_fc_response(six_calls),
        _make_fc_response([("calculator", {"expression": "99 + 99"})]),
    ]
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Compute 6 things")])]
    outcome = run_agent_turn(history, client=mock_client)

    assert outcome["status"] == "done"
    assert "tool call limit reached" in outcome["response"].lower()
    assert mock_client.models.generate_content.call_count == 2
    final_config = mock_client.models.generate_content.call_args_list[1].kwargs["config"]
    assert final_config.tools is None

    # Case 2: Finalization raises an exception with a bearer token -> safe fallback + redacted log
    mock_client_err = MagicMock()
    mock_client_err.models.generate_content.side_effect = [
        _make_fc_response(six_calls),
        RuntimeError("Failed with Bearer tok-secret-456"),
    ]
    with patch("agent.log_tool_execution") as mock_log:
        outcome_err = run_agent_turn(
            [types.Content(role="user", parts=[types.Part.from_text(text="Compute 6 things")])],
            client=mock_client_err,
        )

    assert outcome_err["status"] == "done"
    assert "tool call limit reached" in outcome_err["response"].lower()
    assert "tok-secret-456" not in outcome_err["response"]
    logged_err = mock_log.call_args_list[-1][0][2]["message"]
    assert "tok-secret-456" not in logged_err
    assert "Bearer [REDACTED]" in logged_err


def test_config_error_sanitized_and_generic(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Hi")])]
    with patch("agent.log_tool_execution") as mock_log:
        outcome = run_agent_turn(history, client=None)

    assert outcome["status"] == "error"
    assert "configuration error" in outcome["response"].lower()
    assert mock_log.called


def test_passed_client_reused_across_turn_and_confirmation():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response([("notes_manager", {"operation": "delete", "note_id": 1})]),
        _make_text_response("Deleted."),
    ]
    history = [types.Content(role="user", parts=[types.Part.from_text(text="Delete note 1")])]
    with patch("agent.get_gemini_client") as mock_get_client:
        paused = run_agent_turn(history, client=mock_client)
        assert paused["status"] == "needs_confirmation"
        with patch("agent.execute_tool", return_value={"status": "success"}):
            resumed = resume_after_confirmation(paused, confirmed=True, client=mock_client)
        assert resumed["status"] == "done"
        mock_get_client.assert_not_called()
