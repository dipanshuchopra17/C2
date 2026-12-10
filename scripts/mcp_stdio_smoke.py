"""Start the MCP server over stdio exactly as Claude Desktop would, and call its tools.

    SKA_API_KEYS=hr:me:<key> SKA_API_KEY=<key> python scripts/mcp_stdio_smoke.py
"""

import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "ska.cli", "mcp-stdio"], env=dict(os.environ))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])
            for name, args in [
                ("search_knowledge", {"query": "How much paid annual leave is there each year?"}),
                ("get_document_section", {"doc_id": "hr-salary-bands", "section_id": "band-structure"}),
                ("list_sources", {}),
            ]:
                result = await session.call_tool(name, args)
                data = json.loads(result.content[0].text)
                print(f"\n{name}({args}) ->", json.dumps(data, indent=2)[:700])


asyncio.run(main())
