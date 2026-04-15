from fastmcp import FastMCP
from duckduckgo_search import DDGS
import json

mcp = FastMCP("RAG Web Search Server")

@mcp.tool
def search_web(query: str, max_results: int = 5) -> str:
    """Searches the web for recent information using DuckDuckGo."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return json.dumps(results, indent=2)
    except Exception as e:
        return f"Error searching web: {e}"

@mcp.tool
def create_markdown_report(filename: str, content: str) -> str:
    """Saves the given output content as a .md file."""
    if not filename.endswith(".md"):
        filename += ".md"
    try:
        # Save to the root or data directory
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Report saved successfully to {filename}"
    except Exception as e:
        return f"Error writing file: {e}"

@mcp.tool
def add_to_database(text: str, source: str) -> str:
    """Writes new facts back into the vector DB dynamically."""
    try:
        # For simplicity, we'll append to a live_facts.json that can be picked up by index_data.py
        fact = {"text": text, "source": source}
        with open("data/live_facts.json", "a", encoding="utf-8") as f:
            f.write(json.dumps(fact) + "\n")
        return "Fact successfully added to database queue (data/live_facts.json)."
    except Exception as e:
        return f"Error adding to database: {e}"

if __name__ == "__main__":
    # To run: fastmcp run app/mcp_server.py:mcp --transport http --port 8000
    mcp.run()
