"""
Path: voice/transcriber.py
Voice Layer — real-time audio transcription (Groq Edition).

This module provides the bridge between raw audio bytes and the
supervisor agent.

Architecture:
  Browser mic → WebRTC/WebSocket → AudioStreamTranscriber
                                         │
                              transcribed text callback
                                         │
                              supervisor.handle_voice_command()
"""

from __future__ import annotations

import asyncio
import io
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Abstract transcription interface
# ─────────────────────────────────────────────

class BaseTranscriber(ABC):
    @abstractmethod
    async def transcribe_stream(
        self,
        audio_chunks: AsyncIterator[bytes],
    ) -> AsyncIterator[str]:
        """Yield utterances as they are recognised."""
        ...


# ─────────────────────────────────────────────
# Stub transcriber (for local development)
# ─────────────────────────────────────────────

class StubTranscriber(BaseTranscriber):
    """
    Development stub — reads text lines from stdin instead of real audio.
    """

    async def transcribe_stream(
        self,
        audio_chunks: AsyncIterator[bytes],
    ) -> AsyncIterator[str]:
        # In stub mode we ignore the actual audio bytes and just yield
        # lines entered on stdin (handy for manual integration testing).
        loop = asyncio.get_event_loop()
        while True:
            line: str = await loop.run_in_executor(None, input, "🎤 > ")
            if line.strip().lower() in ("exit", "quit"):
                break
            yield line.strip()


# ─────────────────────────────────────────────
# Groq Whisper integration
# ─────────────────────────────────────────────

class GroqTranscriber(BaseTranscriber):
    """
    Production transcriber using Groq's Whisper Large V3 Turbo model.
    
    Since Groq uses a REST API rather than WebSockets, we buffer the 
    incoming audio chunks and send them in bursts.

    Install:  pip install groq
    Env var:  GROQ_API_KEY
    """

    def __init__(self, api_key: str):
        # pylint: disable=import-outside-toplevel
        try:
            from groq import AsyncGroq
        except ImportError:
            raise RuntimeError("groq not installed — run: pip install groq")
            
        self._client = AsyncGroq(api_key=api_key)
        
        # Buffer size before sending to Groq. 
        # Adjust based on your audio sample rate. 
        # (e.g., 64000 bytes roughly equals 1-2 seconds of standard WebRTC audio)
        self.chunk_limit_bytes = 64000 

    async def transcribe_stream(
        self,
        audio_chunks: AsyncIterator[bytes],
    ) -> AsyncIterator[str]:
        
        buffer = bytearray()

        async for chunk in audio_chunks:
            buffer.extend(chunk)

            # Once the buffer is large enough, send it to Groq
            if len(buffer) >= self.chunk_limit_bytes:
                transcript = await self._transcribe_buffer(buffer)
                if transcript:
                    yield transcript
                buffer.clear()

        # Flush any remaining audio when the stream ends
        if buffer:
            transcript = await self._transcribe_buffer(buffer)
            if transcript:
                yield transcript

    async def _transcribe_buffer(self, buffer: bytearray) -> str:
        """Helper to send the raw bytes to Groq."""
        # Note: Groq expects a valid audio file format (wav, mp3, m4a).
        # If your frontend is sending raw PCM, you will need to wrap the buffer 
        # in a standard WAV header using Python's `wave` module before sending.
        audio_file = ("audio.wav", io.BytesIO(buffer), "audio/wav")
        
        try:
            transcription = await self._client.audio.transcriptions.create(
                file=audio_file,
                model="whisper-large-v3-turbo",
                response_format="json",
                temperature=0.0
            )
            return transcription.text.strip()
        except Exception as exc:
            logger.error("Groq transcription failed: %s", exc)
            return ""


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def get_transcriber(provider: str = "stub", **kwargs) -> BaseTranscriber:
    if provider == "groq":
        return GroqTranscriber(**kwargs)
    if provider == "stub":
        return StubTranscriber()
    raise ValueError(f"Unknown transcription provider: {provider!r}")