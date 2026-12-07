import time
from google.genai import types

from logger import log_tool_execution, sanitize_text
from tools.calculator import calculate
from tools.web_search import web_search
from tools.weather import get_weather
from tools.notes import manage_notes
from tools.file_reader import read_permitted_file

TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="calculator",
        description="Safely evaluate a mathematical expression (e.g., '2 + 3 * 4', '(10 + 5) / 3').",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "expression": types.Schema(
                    type=types.Type.STRING,
                    description="The mathematical expression to evaluate.",
                ),
            },
            required=["expression"],
        ),
    ),
    types.FunctionDeclaration(
        name="web_search",
        description="Search the web for current information and return top results.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "query": types.Schema(
                    type=types.Type.STRING,
                    description="The search query.",
                ),
            },
            required=["query"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_weather",
        description="Get the current weather for a given city using a public REST API.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "city": types.Schema(
                    type=types.Type.STRING,
                    description="Name of the city (e.g., 'Pune', 'London').",
                ),
            },
            required=["city"],
        ),
    ),
    types.FunctionDeclaration(
        name="notes_manager",
        description="Add, list, complete, or delete notes/to-do items. Data persists between runs.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "operation": types.Schema(
                    type=types.Type.STRING,
                    description="Operation to perform: 'add', 'list', 'complete', or 'delete'.",
                    enum=["add", "list", "complete", "delete"],
                ),
                "content": types.Schema(
                    type=types.Type.STRING,
                    description="Text content of the note (required for 'add').",
                ),
                "note_id": types.Schema(
                    type=types.Type.INTEGER,
                    description="Numeric ID of the note (required for 'complete' and 'delete').",
                ),
            },
            required=["operation"],
        ),
    ),
    types.FunctionDeclaration(
        name="file_reader",
        description="Read and summarize a TXT, CSV, or PDF file from the permitted folder.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "filename": types.Schema(
                    type=types.Type.STRING,
                    description="Name of the file inside the permitted folder (e.g., 'sample.txt').",
                ),
            },
            required=["filename"],
        ),
    ),
]

GEMINI_TOOLS = [types.Tool(function_declarations=TOOL_DECLARATIONS)]


_ALLOWED_KEYS = {
    "calculator": {"expression"},
    "web_search": {"query"},
    "get_weather": {"city"},
    "notes_manager": {"operation", "content", "note_id"},
    "file_reader": {"filename"},
}


def validate_tool_args(tool_name: str, args: dict) -> tuple[bool, str]:
    """Validate tool name and input arguments before execution."""
    if tool_name not in _ALLOWED_KEYS:
        return False, f"Unknown tool: {tool_name}"

    if not isinstance(args, dict):
        return False, "Tool arguments must be a dictionary."

    extra_keys = set(args.keys()) - _ALLOWED_KEYS[tool_name]
    if extra_keys:
        return False, f"Unexpected argument(s): {', '.join(sorted(extra_keys))}."

    if tool_name == "calculator":
        expr = args.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            return False, "'expression' must be a non-empty string."
        return True, ""

    if tool_name == "web_search":
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return False, "'query' must be a non-empty string."
        return True, ""

    if tool_name == "get_weather":
        city = args.get("city")
        if not isinstance(city, str) or not city.strip():
            return False, "'city' must be a non-empty string."
        return True, ""

    if tool_name == "notes_manager":
        op = args.get("operation")
        if not isinstance(op, str) or op not in {"add", "list", "complete", "delete"}:
            return False, "'operation' must be one of: add, list, complete, delete."
        if op == "add":
            content = args.get("content")
            if not isinstance(content, str) or not content.strip():
                return False, "'content' must be a non-empty string for 'add'."
        if op in {"complete", "delete"}:
            note_id = args.get("note_id")
            if not isinstance(note_id, int) or isinstance(note_id, bool):
                return False, "'note_id' must be an integer for 'complete' and 'delete'."
        return True, ""

    if tool_name == "file_reader":
        filename = args.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            return False, "'filename' must be a non-empty string."
        return True, ""

    return False, f"Unknown tool: {tool_name}"


def execute_tool(tool_name: str, args: dict) -> dict:
    """Validate, execute, and log a tool call."""
    start = time.perf_counter()
    safe_args = args if isinstance(args, dict) else {"raw": str(args)}

    valid, err_msg = validate_tool_args(tool_name, safe_args)
    if not valid:
        result = {"status": "error", "message": err_msg}
        duration_ms = (time.perf_counter() - start) * 1000
        log_tool_execution(tool_name, safe_args, result, duration_ms, "error")
        return result

    try:
        if tool_name == "calculator":
            result = calculate(safe_args["expression"])
        elif tool_name == "web_search":
            result = web_search(safe_args["query"])
        elif tool_name == "get_weather":
            result = get_weather(safe_args["city"])
        elif tool_name == "notes_manager":
            result = manage_notes(
                operation=safe_args["operation"],
                content=safe_args.get("content"),
                note_id=safe_args.get("note_id"),
            )
        elif tool_name == "file_reader":
            result = read_permitted_file(safe_args["filename"])
        else:
            result = {"status": "error", "message": f"Unknown tool: {tool_name}"}
    except Exception as exc:
        result = {"status": "error", "message": f"Unexpected tool error: {sanitize_text(str(exc))}"}

    if not isinstance(result, dict) or "status" not in result:
        result = {"status": "error", "message": "Tool returned an unexpected response format."}

    duration_ms = (time.perf_counter() - start) * 1000
    status = "success" if result.get("status") == "success" else "error"
    log_tool_execution(tool_name, safe_args, result, duration_ms, status)
    return result
