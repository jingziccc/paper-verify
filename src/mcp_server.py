"""官方 MCP Python SDK 工具服务端（兼容 mcp v2 MCPServer 与 v1 FastMCP）。"""

from __future__ import annotations

import json
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPFactory
except ImportError:  # 兼容 mcp < 2.0
    from mcp.server.fastmcp import FastMCP as _MCPFactory  # type: ignore

from .agent import PaperVerifyAgent
from .tools import safe_python_calc


def create_mcp_server(agent: PaperVerifyAgent) -> Any:
    """使用官方 `@mcp.tool()` 装饰器暴露 4 项文档核验与安全计算工具。"""
    mcp = _MCPFactory("paper-verify")

    @mcp.tool()
    def list_documents() -> list[str]:
        """列出当前知识库中已索引的论文或财报文档 ID。"""
        return sorted({c.doc_id for c in agent.table_chunks})

    @mcp.tool()
    def hybrid_search(query: str, top_k: int = 5, doc_hint: str | None = None) -> str:
        """在文档正文与完整实验表格上执行 BM25 + 向量 RRF 混合检索。"""
        hits = agent.hybrid_retriever.retrieve(query, top_k=top_k, doc_hint=doc_hint)
        data = [
            {
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "score": h.score,
                "content": h.chunk.content[:900],
            }
            for h in hits
        ]
        return json.dumps(data, ensure_ascii=False)

    @mcp.tool()
    def python_calc(expression: str, scope_consistent: bool = True) -> str:
        """受限 Python AST 算术沙箱（口径不一致时自动拦截）。"""
        return safe_python_calc(expression, scope_consistent=scope_consistent).model_dump_json()

    @mcp.tool()
    def verify_claim(question: str) -> str:
        """运行完整 LangGraph 五态核验 Agent，返回状态判定、AST 验算与引用出处。"""
        return agent.run(question, pipeline="verify_agent").model_dump_json()

    return mcp
