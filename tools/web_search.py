from ddgs import DDGS
from logger import sanitize_text


def web_search(query: str, max_results: int = 5) -> dict:
    """Search the web using DuckDuckGo and return top results."""
    try:
        with DDGS(timeout=10) as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
        results = [
            {
                "title": item.get("title", ""),
                "url": item.get("href", ""),
                "snippet": item.get("body", ""),
            }
            for item in raw_results
        ]
        if not results:
            return {
                "status": "error",
                "query": query,
                "results": [],
                "message": f"No search results found for query: {query}",
            }
        return {"status": "success", "query": query, "results": results}
    except Exception as exc:
        return {"status": "error", "message": f"Web search failed: {sanitize_text(str(exc))}"}
