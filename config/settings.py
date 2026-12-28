import os
from pathlib import Path
from dotenv import load_dotenv

# Load env file from project root
BASE_DIR = Path(__file__).resolve().parent.parent
env_path = BASE_DIR / ".env"
loaded = load_dotenv(dotenv_path=env_path, override=True)

class Settings:
    EXOTEL_ACCOUNT_SID: str = os.getenv("EXOTEL_ACCOUNT_SID", "")
    EXOTEL_API_KEY: str = os.getenv("EXOTEL_API_KEY", "")
    EXOTEL_API_TOKEN: str = os.getenv("EXOTEL_API_TOKEN", "")
    EXOTEL_CALLER_ID: str = os.getenv("EXOTEL_CALLER_ID", "")
    EXOTEL_API_URL: str = os.getenv("EXOTEL_API_URL", "https://api.in.exotel.com")
    
    SARVAM_API_KEY: str = os.getenv("SARVAM_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

    # Provider selection (auto-defaults to free Groq + Edge TTS when Sarvam key is not set)
    STT_PROVIDER: str = os.getenv("STT_PROVIDER", "sarvam" if os.getenv("SARVAM_API_KEY", "").strip() else "groq").lower()
    TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "sarvam" if os.getenv("SARVAM_API_KEY", "").strip() else "edge").lower()
    DEFAULT_LANGUAGE: str = os.getenv("DEFAULT_LANGUAGE", "te-IN")

    # Meta WhatsApp Cloud Calling API
    WHATSAPP_TOKEN: str = os.getenv("WHATSAPP_TOKEN", "")
    WHATSAPP_PHONE_NUMBER_ID: str = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")
    WHATSAPP_VERIFY_TOKEN: str = os.getenv("WHATSAPP_VERIFY_TOKEN", "")
    WHATSAPP_API_VERSION: str = os.getenv("WHATSAPP_API_VERSION", "v21.0")

    # Optional TURN relay server for WebRTC media behind NAT/cloud hosts (e.g. Render)
    TURN_URL: str = os.getenv("TURN_URL", "")
    TURN_USERNAME: str = os.getenv("TURN_USERNAME", "")
    TURN_CREDENTIAL: str = os.getenv("TURN_CREDENTIAL", "")

    # Optional NAT IP mapping for EC2/cloud VMs (rewrites private host IP in SDP answer)
    PRIVATE_IP: str = os.getenv("PRIVATE_IP", "")
    PUBLIC_IP: str = os.getenv("PUBLIC_IP", "")

    # LiveKit Cloud WhatsApp Connector (replaces raw aiortc when set)
    LIVEKIT_URL: str = os.getenv("LIVEKIT_URL", "")
    LIVEKIT_API_KEY: str = os.getenv("LIVEKIT_API_KEY", "")
    LIVEKIT_API_SECRET: str = os.getenv("LIVEKIT_API_SECRET", "")
    
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///voice_calling.db")
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    WEBSOCKET_URL: str = os.getenv("WEBSOCKET_URL", "ws://localhost:8000/ws/media")
    VAD_MODE: str = os.getenv("VAD_MODE", "silero")
    
    # Path configuration
    BASE_DIR: Path = BASE_DIR
    PROMPTS_DIR: Path = BASE_DIR / "config" / "prompts"
    STYLE_TEMPLATES_DIR: Path = PROMPTS_DIR / "style_templates"

settings = Settings()
