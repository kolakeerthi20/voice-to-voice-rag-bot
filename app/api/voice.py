from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from app.voice.realtime import VoiceSession

router = APIRouter()

@router.websocket("/ws")
async def ws_voice(ws: WebSocket):
    await ws.accept()
    session = VoiceSession(ws)
    try:
        await session.run()
    except WebSocketDisconnect:
        await session.close()
