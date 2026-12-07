import json
from pathlib import Path

DEFAULT_NOTES_PATH = Path("data/notes.json")


def _load_notes(notes_path: Path) -> list[dict]:
    if not notes_path.exists():
        return []
    with open(notes_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Notes storage is corrupted: expected a list.")
    for item in data:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), int)
            or isinstance(item.get("id"), bool)
            or not isinstance(item.get("content"), str)
            or not isinstance(item.get("completed"), bool)
        ):
            raise ValueError("Notes storage is corrupted: invalid note entry.")
    return data


def _save_notes(notes: list[dict], notes_path: Path) -> None:
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    with open(notes_path, "w", encoding="utf-8") as f:
        json.dump(notes, f, indent=2, ensure_ascii=False)


def manage_notes(
    operation: str,
    content: str | None = None,
    note_id: int | None = None,
    notes_path: Path = DEFAULT_NOTES_PATH,
) -> dict:
    """Add, list, complete, or delete notes stored in a local JSON file."""
    try:
        notes = _load_notes(notes_path)
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        return {"status": "error", "message": f"Failed to load notes storage: {exc}"}

    if operation == "add":
        if not content or not content.strip():
            return {"status": "error", "message": "Note content is required for 'add'."}
        next_id = max((n["id"] for n in notes), default=0) + 1
        note = {"id": next_id, "content": content.strip(), "completed": False}
        notes.append(note)
        _save_notes(notes, notes_path)
        return {"status": "success", "operation": "add", "note": note}

    if operation == "list":
        return {"status": "success", "operation": "list", "notes": notes}

    if operation == "complete":
        if note_id is None:
            return {"status": "error", "message": "note_id is required for 'complete'."}
        for note in notes:
            if note["id"] == note_id:
                note["completed"] = True
                _save_notes(notes, notes_path)
                return {"status": "success", "operation": "complete", "note": note}
        return {"status": "error", "message": f"Note with id {note_id} not found."}

    if operation == "delete":
        if note_id is None:
            return {"status": "error", "message": "note_id is required for 'delete'."}
        for idx, note in enumerate(notes):
            if note["id"] == note_id:
                deleted = notes.pop(idx)
                _save_notes(notes, notes_path)
                return {"status": "success", "operation": "delete", "deleted_note": deleted}
        return {"status": "error", "message": f"Note with id {note_id} not found."}

    return {"status": "error", "message": f"Unsupported operation: {operation}"}
