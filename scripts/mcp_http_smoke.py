"""Call the HTTP MCP server with a given API key and print what each tool returns.

    python scripts/mcp_http_smoke.py <api key> [url]
"""

import asyncio
import json
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

KEY = sys.argv[1]
URL = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8001/mcp"


async def main() -> None:
    async with streamablehttp_client(URL, headers={"X-API-Key": KEY}) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])
            for name, args in [
                ("search_knowledge", {"query": "How much is a Band C salary per year?"}),
                ("get_document_section", {"doc_id": "hr-salary-bands", "section_id": "band-structure"}),
            ]:
                result = await session.call_tool(name, args)
                data = json.loads(result.content[0].text)
                text = json.dumps(data, indent=2)
                print(f"\n{name}({json.dumps(args)})\n{text[:600]}")
            sources = json.loads((await session.call_tool("list_sources", {})).content[0].text)["sources"]
            print("\nlist_sources ->", [s["doc_id"] for s in sources])


asyncio.run(main())
