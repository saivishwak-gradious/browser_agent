"""
Path: api/server.py

FastAPI application — WebSocket endpoint for real-time voice commands.
"""
from __future__ import annotations

import sys
import asyncio

# FORCE WINDOWS TO USE THE CORRECT LOOP FOR PLAYWRIGHT
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import logging
import uuid
import os
import json
import io
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from groq import AsyncGroq

from agents.supervisor import handle_voice_command
from utils.context import BrowserContext

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Voice Browser Agent starting…")
    yield
    for ctx in list(BrowserContext._registry.values()):
        await ctx.close()
    logger.info("All browser sessions closed.")

app = FastAPI(title="Voice Browser Agent", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/sessions")
async def create_session(headless: bool = False, start_url: str = "https://www.google.com"):
    session_id = str(uuid.uuid4())
    await BrowserContext.create(
        session_id=session_id,
        headless=headless,
        start_url=start_url,
        slow_mo=50,
    )
    return {"session_id": session_id, "start_url": start_url}

@app.delete("/sessions/{session_id}")
async def close_session(session_id: str):
    try:
        ctx = BrowserContext.get(session_id)
        await ctx.close()
        return {"closed": session_id}
    except KeyError:
        return {"error": "session not found"}

# ─────────────────────────────────────────────
# WebSocket: Audio Stream & Agent Execution
# ─────────────────────────────────────────────

# @app.websocket("/ws/voice")
# async def voice_ws(ws: WebSocket):
#     await ws.accept()
#     logger.info("WebSocket connected")
    
#     conversation_history: list[dict] = []
#     session_state = {"id": None}
#     client = AsyncGroq(api_key=os.environ.get("GROQ_API_KEY"))

#     try:
#         while True:
#             # Wait for messages from the browser UI
#             message = await ws.receive()
            
#             # 1. HANDLE BROWSER REFRESH / DISCONNECT SAFELY (Fixes the RuntimeError)
#             if message.get("type") == "websocket.disconnect":
#                 logger.info("Browser disconnected normally.")
#                 break
            
#             # 2. IF UI SENDS TEXT (Session Setup)
#             elif "text" in message and message["text"]:
#                 try:
#                     data = json.loads(message["text"])
#                     if data.get("type") == "init":
#                         session_state["id"] = data.get("session_id")
#                         logger.info(f"Targeting Session: {session_state['id']}")
#                 except Exception:
#                     pass
            
#             # 3. IF UI SENDS RAW AUDIO BYTES (Push-To-Talk)
#             elif "bytes" in message and message["bytes"]:
#                 if not session_state["id"]:
#                     await ws.send_json({"type": "error", "detail": "Missing Session ID"})
#                     continue
                    
#                 audio_bytes = message["bytes"]
#                 logger.info(f"Processing audio chunk: {len(audio_bytes)} bytes")
                
#                 try:
#                     # Instantly transcribe the WebM audio bytes using Groq
#                     audio_file = ("audio.webm", io.BytesIO(audio_bytes), "audio/webm")
#                     transcription = await client.audio.transcriptions.create(
#                         file=audio_file,
#                         model="whisper-large-v3-turbo",
#                         response_format="json",
#                         temperature=0.0
#                     )
                    
#                     transcript = transcription.text.strip()
#                     logger.info(f"🎤 Heard: {transcript}")
#                     await ws.send_json({"type": "ack", "transcript": transcript})
                    
#                     # Send text to Agent Supervisor
#                     result = await handle_voice_command(
#                         transcript=transcript,
#                         session_id=session_state["id"],
#                         history=conversation_history,
#                     )
                    
#                     # Update Memory
#                     conversation_history = result.get("messages", [])[-20:]
#                     action = result.get("action_result", {})
                    
#                     # Send result back to UI
#                     await ws.send_json({
#                         "type": "result",
#                         "success": action.get("success", False),
#                         "summary": action.get("summary", ""),
#                         "intent": result.get("intent", "")
#                     })
                    
#                 except Exception as e:
#                     logger.error(f"Agent error: {e}")
#                     await ws.send_json({"type": "error", "detail": str(e)})

#     except Exception as e:
#         logger.error(f"WebSocket error: {e}")




# ─────────────────────────────────────────────
# WebSocket: Audio Stream & Agent Execution
# ─────────────────────────────────────────────

@app.websocket("/ws/voice")
async def voice_ws(ws: WebSocket):
    import io
    from groq import AsyncGroq
    
    await ws.accept()
    logger.info("WebSocket connected")
    
    conversation_history: list[dict] = []
    session_state = {"id": None}
    client = AsyncGroq(api_key=os.environ.get("GROQ_API_KEY"))

    try:
        while True:
            # Safely receive message and catch the VS Code RuntimeError
            try:
                message = await ws.receive()
            except RuntimeError:
                logger.info("WebSocket dropped by client refresh.")
                break
            
            msg_type = message.get("type")
            
            # 1. HANDLE BROWSER REFRESH
            if msg_type == "websocket.disconnect":
                logger.info("Browser disconnected normally.")
                break
            
            # 2. IF UI SENDS TEXT (Session Setup)
            elif "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "init":
                        session_state["id"] = data.get("session_id")
                        logger.info(f"Targeting Session: {session_state['id']}")
                except Exception:
                    pass
            
            # 3. IF UI SENDS RAW AUDIO BYTES (Push-To-Talk)
            elif "bytes" in message and message["bytes"] is not None:
                audio_bytes = message["bytes"]
                logger.info(f"✅ SUCCESS! Received audio payload of {len(audio_bytes)} bytes!")
                
                if not session_state["id"]:
                    await ws.send_json({"type": "error", "detail": "Missing Session ID"})
                    continue
                
                try:
                    # Instantly transcribe the WebM audio bytes using Groq
                    audio_file = ("audio.webm", io.BytesIO(audio_bytes), "audio/webm")
                    transcription = await client.audio.transcriptions.create(
                        file=audio_file,
                        model="whisper-large-v3-turbo",
                        language="en",
                        prompt="leap.gradious.com",
                        response_format="json",
                        temperature=0.0
                    )
                    
                    transcript = transcription.text.strip()
                    logger.info(f"🎤 Heard: {transcript}")
                    await ws.send_json({"type": "ack", "transcript": transcript})
                    
                    # Send text to Agent Supervisor
                    result = await handle_voice_command(
                        transcript=transcript,
                        session_id=session_state["id"],
                        history=conversation_history,
                    )
                    
                    # Update Memory
                    conversation_history = result.get("messages", [])[-20:]
                    action = result.get("action_result", {})
                    
                    # Send result back to UI
                    await ws.send_json({
                        "type": "result",
                        "success": action.get("success", False),
                        "summary": action.get("summary", ""),
                        "intent": result.get("intent", "")
                    })
                    
                except Exception as e:
                    logger.error(f"Agent error: {e}")
                    await ws.send_json({"type": "error", "detail": str(e)})
            else:
                logger.warning(f"Received unknown frame: {message.keys()}")

    except Exception as e:
        logger.error(f"WebSocket fatal error: {e}")

app.get("/")
async def root():
    return {"message": "Voice Browser Agent is running. Connect via WebSocket at /ws/voice."}

app.get("/health")
async def health_check():
    return {"status": "ok"}

# Server index.html
@app.get("/agent")
async def get_agent_ui():
    from fastapi.responses import HTMLResponse
    with open("index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)

# Server voice-agent-pip.html
@app.get("/agent-pip")
async def get_agent_ui():
    from fastapi.responses import HTMLResponse
    with open("voice-agent-pip.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)

if __name__ == "__main__":
    # Ensure the policy is applied in the main thread
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    # We create the server configuration manually
    config = uvicorn.Config(
        "api.server:app",
        host="127.0.0.1",
        port=8000,
        reload=False,  # CRITICAL: MUST be False on Windows for Playwright
        loop="asyncio"
    )
    server = uvicorn.Server(config)
    
    # We use asyncio.run to ensure it uses the Proactor policy
    try:
        asyncio.run(server.serve())
    except KeyboardInterrupt:
        logger.info("Server stopped by user.")