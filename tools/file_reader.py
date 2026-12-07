import csv
from pathlib import Path
from pypdf import PdfReader

DEFAULT_PERMITTED_DIR = Path("data/permitted_files")
ALLOWED_EXTENSIONS = {".txt", ".csv", ".pdf"}
MAX_CHARS = 4000
MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024
MAX_PDF_PAGES = 20


def read_permitted_file(
    filename: str,
    permitted_dir: Path = DEFAULT_PERMITTED_DIR,
) -> dict:
    """Read and summarize a TXT, CSV, or PDF file from the permitted folder only."""
    base_dir = permitted_dir.resolve()
    try:
        target_path = (base_dir / filename).resolve()
        target_path.relative_to(base_dir)
    except ValueError:
        return {"status": "error", "message": "Access denied: path is outside the permitted folder."}

    if target_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return {
            "status": "error",
            "message": f"Unsupported file type '{target_path.suffix}'. Only .txt, .csv, and .pdf are allowed.",
        }

    if not target_path.is_file():
        return {"status": "error", "message": f"File not found: {filename}"}

    try:
        if target_path.stat().st_size > MAX_FILE_SIZE_BYTES:
            return {
                "status": "error",
                "message": f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
            }
        ext = target_path.suffix.lower()
        if ext == ".txt":
            text = target_path.read_text(encoding="utf-8")
        elif ext == ".csv":
            with open(target_path, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            text = "\n".join([", ".join(row) for row in rows])
        else:  # .pdf
            reader = PdfReader(str(target_path))
            pages = [page.extract_text() or "" for page in reader.pages[:MAX_PDF_PAGES]]
            text = "\n".join(pages).strip()

        truncated = len(text) > MAX_CHARS
        return {
            "status": "success",
            "filename": target_path.name,
            "content": text[:MAX_CHARS],
            "truncated": truncated,
        }
    except Exception as exc:
        return {"status": "error", "message": f"Failed to read file: {exc}"}
