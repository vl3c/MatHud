"""Text to speech."""

from __future__ import annotations

from typing import cast

from flask import Response, request
from flask.typing import ResponseReturnValue

from server.app_manager import AppManager, JsonValue, MatHudFlask
from server.routes.auth import require_auth
from server.routes.responses import error_response
from server.tts_manager import get_tts_manager


def register(app: MatHudFlask) -> None:
    @app.route("/api/tts", methods=["POST"])
    @require_auth
    def generate_tts() -> ResponseReturnValue:
        """Generate text-to-speech audio from text.

        Uses Kokoro-82M for local TTS generation.

        Request body:
            text (str): Text to convert to speech
            voice (str, optional): Voice ID (default: am_michael)

        Returns:
            audio/wav: WAV audio bytes on success
            JSON error response on failure
        """
        request_payload = request.get_json(silent=True)
        if not isinstance(request_payload, dict):
            return error_response("Invalid request body", 400)

        text = request_payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return error_response("Text is required", 400)

        voice_raw = request_payload.get("voice")
        voice = voice_raw if isinstance(voice_raw, str) else None

        tts_manager = get_tts_manager()

        if not tts_manager.is_available():
            return error_response(
                'TTS service is not available. Kokoro is not installed or failed to load (see "Environment Setup" in README.md).',
                503,
            )

        # Use threaded version to allow Ctrl+C signal handling
        success, result = tts_manager.generate_speech_threaded(
            text=text,
            voice=voice,
        )

        if not success:
            return error_response(str(result), 500)

        # Return WAV audio bytes
        return Response(
            result,
            mimetype="audio/wav",
            headers={
                "Content-Type": "audio/wav",
                "Content-Disposition": 'inline; filename="tts_output.wav"',
            },
        )

    @app.route("/api/tts/voices", methods=["GET"])
    @require_auth
    def get_tts_voices() -> ResponseReturnValue:
        """Get available TTS voices.

        Returns:
            JSON response with list of voice IDs
        """
        tts_manager = get_tts_manager()
        return AppManager.make_response(
            data=cast(
                JsonValue,
                {
                    "voices": tts_manager.get_voices(),
                    "default_voice": tts_manager.DEFAULT_VOICE,
                    "available": tts_manager.is_available(),
                },
            )
        )
