"""MCP Streamable HTTP 端点（POST /mcp）：
支持跨容器/远程无状态水平扩展，通过 Authorization: Bearer <JWT> 传递真实多租户身份，
复用了与 stdio server 同一份纯函数 JSON-RPC 2.0 协议层（app.mcp.server.handle_message）。
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import JSONResponse

from app.core.deps import get_current_user_short_lived
from app.db.models import User
from app.mcp import protocol
from app.mcp.protocol import ProtocolError
from app.mcp.server import handle_message
from app.mcp.tools import build_tools, mcp_identity_context

router = APIRouter(tags=["mcp"])


@router.post("/mcp")
async def mcp_streamable_http(
    request: Request,
    user: User = Depends(get_current_user_short_lived),
) -> Response:
    """MCP Streamable HTTP 单端点：校验 Bearer JWT 后以当前用户身份执行 JSON-RPC 2.0 请求。"""
    raw_bytes = await request.body()
    raw_text = raw_bytes.decode("utf-8", errors="replace").strip()

    try:
        message = protocol.parse_message(raw_text)
    except ProtocolError as exc:
        err_payload = protocol.failure(None, exc.code, exc.message, exc.data)
        return JSONResponse(
            content=err_payload,
            status_code=status.HTTP_400_BAD_REQUEST,
            headers={"MCP-Protocol-Version": protocol.PROTOCOL_VERSION},
        )

    tools = build_tools()
    with mcp_identity_context(user.email):
        response = await handle_message(message, tools)

    if response is None:
        return Response(
            status_code=status.HTTP_202_ACCEPTED,
            headers={"MCP-Protocol-Version": protocol.PROTOCOL_VERSION},
        )

    return JSONResponse(
        content=response,
        status_code=status.HTTP_200_OK,
        headers={"MCP-Protocol-Version": protocol.PROTOCOL_VERSION},
    )
