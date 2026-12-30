import asyncio

from starlette import status
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class LostEngineMiddleware:
    """Answer 502 for an engine that is gone, like the router does: vLLM answers 500 once it knows that its engine died,
    and a stopping server cancels the requests that its engine left unanswered."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_lost(message: Message) -> None:
            failed = message.get("status") == status.HTTP_500_INTERNAL_SERVER_ERROR
            if failed and scope["app"].state.engine_client.errored:
                message = {**message, "status": status.HTTP_502_BAD_GATEWAY}
            await send(message)

        try:
            await self.app(scope, receive, send_lost)
        except asyncio.CancelledError:
            response = JSONResponse({"error": "The engine stopped"}, status.HTTP_502_BAD_GATEWAY)
            await response(scope, receive, send)
