import sys
import logging
from config.settings import settings

logger = logging.getLogger(__name__)

def check_env_vars():
    """
    Validate that required environment variables are present and non-empty.
    Exits immediately if GROQ_API_KEY is missing, or if Sarvam is selected without a key.
    """
    required_keys = {
        "GROQ_API_KEY": settings.GROQ_API_KEY,
    }
    if settings.STT_PROVIDER == "sarvam" or settings.TTS_PROVIDER == "sarvam":
        required_keys["SARVAM_API_KEY"] = settings.SARVAM_API_KEY

    for key, value in required_keys.items():
        if not value or "mock_" in str(value):
            print(f"[STARTUP ERROR] {key} is missing from .env\nPlease add it and restart the server.", file=sys.stderr)
            sys.exit(1)
