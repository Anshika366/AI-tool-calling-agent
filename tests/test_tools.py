import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import requests

from logger import log_tool_execution
from tools import execute_tool, validate_tool_args
from tools.calculator import calculate
from tools.file_reader import read_permitted_file
from tools.notes import manage_notes
from tools.weather import get_weather
from tools.web_search import web_search


def test_calculator_valid_and_invalid():
    assert calculate("2 + 3 * 4")["result"] == 14
    assert calculate("(10 - 2) / 4")["result"] == 2.0

    div_zero = calculate("5 / 0")
    assert div_zero["status"] == "error"
    assert "zero" in div_zero["message"].lower()

    unsafe = calculate("__import__('os').system('echo hi')")
    assert unsafe["status"] == "error"


def test_web_search_success_and_error():
    mock_ddgs = MagicMock()
    mock_ddgs.__enter__.return_value = mock_ddgs
    mock_ddgs.text.return_value = [
        {"title": "Python", "href": "https://python.org", "body": "Python lang"}
    ]
    with patch("tools.web_search.DDGS", return_value=mock_ddgs):
        res = web_search("python")
        assert res["status"] == "success"
        assert len(res["results"]) == 1
        assert res["results"][0]["title"] == "Python"

    mock_empty_ddgs = MagicMock()
    mock_empty_ddgs.__enter__.return_value = mock_empty_ddgs
    mock_empty_ddgs.text.return_value = []
    with patch("tools.web_search.DDGS", return_value=mock_empty_ddgs):
        empty_res = web_search("xyznonexistentquery123")
        assert empty_res["status"] == "error"
        assert empty_res["results"] == []
        assert "no search results" in empty_res["message"].lower()

    with patch("tools.web_search.DDGS", side_effect=RuntimeError("Network down")):
        err = web_search("python")
        assert err["status"] == "error"
        assert "Network down" in err["message"]


def test_weather_success_and_timeout():
    geo_resp = MagicMock()
    geo_resp.json.return_value = {
        "results": [{"name": "Pune", "country": "India", "latitude": 18.52, "longitude": 73.85}]
    }
    weather_resp = MagicMock()
    weather_resp.json.return_value = {
        "current": {
            "temperature_2m": 28.5,
            "precipitation": 0.0,
            "weather_code": 1,
            "wind_speed_10m": 12.0,
        }
    }
    with patch("tools.weather.requests.get", side_effect=[geo_resp, weather_resp]):
        res = get_weather("Pune")
        assert res["status"] == "success"
        assert res["city"] == "Pune"
        assert res["temperature_c"] == 28.5

    with patch("tools.weather.requests.get", side_effect=requests.Timeout("timed out")):
        err = get_weather("Pune")
        assert err["status"] == "error"
        assert "timed out" in err["message"].lower()


def test_notes_crud_and_persistence(tmp_path):
    notes_file = tmp_path / "notes.json"

    added = manage_notes("add", content="Buy milk", notes_path=notes_file)
    assert added["status"] == "success"
    note_id = added["note"]["id"]

    listed = manage_notes("list", notes_path=notes_file)
    assert len(listed["notes"]) == 1
    assert listed["notes"][0]["completed"] is False

    completed = manage_notes("complete", note_id=note_id, notes_path=notes_file)
    assert completed["note"]["completed"] is True

    deleted = manage_notes("delete", note_id=note_id, notes_path=notes_file)
    assert deleted["status"] == "success"
    assert manage_notes("list", notes_path=notes_file)["notes"] == []


def test_file_reader_txt_csv_pdf_missing_and_security(tmp_path):
    permitted = tmp_path / "permitted_files"
    permitted.mkdir()
    (permitted / "hello.txt").write_text("Hello world", encoding="utf-8")
    (permitted / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (permitted / "doc.pdf").write_bytes(b"%PDF-1.4 mock")
    (tmp_path / "secret.txt").write_text("SECRET", encoding="utf-8")

    txt_res = read_permitted_file("hello.txt", permitted_dir=permitted)
    assert txt_res["status"] == "success"
    assert "Hello world" in txt_res["content"]

    csv_res = read_permitted_file("data.csv", permitted_dir=permitted)
    assert csv_res["status"] == "success"
    assert "1, 2" in csv_res["content"]

    mock_reader = SimpleNamespace(pages=[SimpleNamespace(extract_text=lambda: "PDF Page 1")])
    with patch("tools.file_reader.PdfReader", return_value=mock_reader):
        pdf_res = read_permitted_file("doc.pdf", permitted_dir=permitted)
        assert pdf_res["status"] == "success"
        assert "PDF Page 1" in pdf_res["content"]

    missing_res = read_permitted_file("does_not_exist.txt", permitted_dir=permitted)
    assert missing_res["status"] == "error"
    assert "not found" in missing_res["message"].lower()

    traversal_res = read_permitted_file("../secret.txt", permitted_dir=permitted)
    assert traversal_res["status"] == "error"
    assert "access denied" in traversal_res["message"].lower()

    bad_ext = read_permitted_file("script.py", permitted_dir=permitted)
    assert bad_ext["status"] == "error"
    assert "unsupported file type" in bad_ext["message"].lower()


def test_validation_and_secret_redaction_logging(tmp_path):
    valid, _ = validate_tool_args("calculator", {"expression": "1+1"})
    assert valid is True

    valid, msg = validate_tool_args("calculator", {"expression": "1+1", "extra": 123})
    assert valid is False
    assert "unexpected argument" in msg.lower()

    valid, msg = validate_tool_args("notes_manager", {"operation": "delete", "note_id": "abc"})
    assert valid is False
    assert "integer" in msg.lower()

    valid_non_str, _ = validate_tool_args("notes_manager", {"operation": 123})
    assert valid_non_str is False

    log_file = tmp_path / "agent.log"
    log_tool_execution(
        "web_search",
        {"query": "test", "api_key": "secret-123", "nested": {"token": "tok-456"}},
        {"status": "success", "authorization": "Bearer xyz", "gemini_api_key": "gem-789"},
        1.5,
        "success",
        log_file=log_file,
    )
    entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1
    assert entries[0]["inputs"]["api_key"] == "[REDACTED]"
    assert entries[0]["inputs"]["nested"]["token"] == "[REDACTED]"
    assert entries[0]["output"]["authorization"] == "[REDACTED]"
    assert entries[0]["output"]["gemini_api_key"] == "[REDACTED]"

    res = execute_tool("unknown_tool", {})
    assert res["status"] == "error"


def test_execute_tool_exception_sanitization_and_malformed_return(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-tool-key-111")

    with (
        patch("tools.calculate", side_effect=RuntimeError("Crash with secret-tool-key-111 and Bearer tok-222")),
        patch("tools.log_tool_execution") as mock_log,
    ):
        err_res = execute_tool("calculator", {"expression": "1+1"})

    assert err_res["status"] == "error"
    assert "secret-tool-key-111" not in err_res["message"]
    assert "tok-222" not in err_res["message"]
    assert "[REDACTED]" in err_res["message"]
    assert mock_log.call_args[0][4] == "error"

    with (
        patch("tools.calculate", return_value="not-a-dict"),
        patch("tools.log_tool_execution") as mock_log_bad,
    ):
        bad_res = execute_tool("calculator", {"expression": "1+1"})

    assert bad_res["status"] == "error"
    assert "unexpected response format" in bad_res["message"].lower()
    assert mock_log_bad.call_args[0][4] == "error"


def test_security_and_validation_regressions(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-abc")

    # 1. Calculator limits: oversized expression, huge exponent, non-finite result
    assert calculate("1+" * 120 + "1")["status"] == "error"
    assert calculate("2 ** 500")["status"] == "error"
    assert calculate("1e308 * 1e308")["status"] == "error"

    # 2. Weather incomplete JSON
    geo_resp = MagicMock()
    geo_resp.json.return_value = {"results": [{"name": "Pune", "latitude": 18.5, "longitude": 73.8}]}
    bad_weather = MagicMock()
    bad_weather.json.return_value = {"current": {}}
    with patch("tools.weather.requests.get", side_effect=[geo_resp, bad_weather]):
        w_res = get_weather("Pune")
        assert w_res["status"] == "error"

    # 3. Web search secret redaction
    with patch("tools.web_search.DDGS", side_effect=RuntimeError("Failed with Bearer tok-xyz")):
        ws_err = web_search("python")
        assert ws_err["status"] == "error"
        assert "tok-xyz" not in ws_err["message"]
        assert "Bearer [REDACTED]" in ws_err["message"]

    # 4. Corrupted notes.json is not overwritten and returns error
    bad_notes = tmp_path / "bad_notes.json"
    bad_notes.write_text("{not valid json", encoding="utf-8")
    n_res = manage_notes("list", notes_path=bad_notes)
    assert n_res["status"] == "error"
    assert bad_notes.read_text(encoding="utf-8") == "{not valid json"

    # 5. File reader size limit & PDF page limit
    permitted = tmp_path / "permitted"
    permitted.mkdir()
    big_file = permitted / "big.txt"
    big_file.write_text("x", encoding="utf-8")
    with patch("tools.file_reader.MAX_FILE_SIZE_BYTES", 0):
        fr_big = read_permitted_file("big.txt", permitted_dir=permitted)
        assert fr_big["status"] == "error"
        assert "maximum allowed size" in fr_big["message"].lower()

    pdf_file = permitted / "many.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    pages = [SimpleNamespace(extract_text=lambda i=i: f"P{i}") for i in range(25)]
    with patch("tools.file_reader.PdfReader", return_value=SimpleNamespace(pages=pages)):
        fr_pdf = read_permitted_file("many.pdf", permitted_dir=permitted)
        assert fr_pdf["status"] == "success"
        assert "P19" in fr_pdf["content"]
        assert "P20" not in fr_pdf["content"]

    # 6. Logger sanitize_data redacts secrets inside ordinary string values
    log_file = tmp_path / "str_redact.log"
    log_tool_execution(
        "calculator",
        {"note": "using secret-key-abc and Bearer tok-999"},
        {"msg": ["AIzaSyDummyKey12345"]},
        1.0,
        "success",
        log_file=log_file,
    )
    logged = log_file.read_text(encoding="utf-8")
    assert "secret-key-abc" not in logged
    assert "tok-999" not in logged
    assert "AIzaSyDummyKey12345" not in logged
    assert "[REDACTED]" in logged
