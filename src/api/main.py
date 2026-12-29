import sys
import os
# Add project root directory to import path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import uvicorn
import logging
from logging.handlers import RotatingFileHandler
from fastapi import FastAPI, Header, HTTPException, UploadFile, File, BackgroundTasks, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from config.settings import settings
from src.storage.database import init_db, get_call_logs, get_db_path
from src.telephony.webhook_routes import router as webhook_router
from src.telephony.exotel_handler import router as ws_router
from src.telephony.meta_whatsapp_handler import router as meta_router
import shutil
import os
import asyncio
from pathlib import Path
import httpx

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler("server.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)

from src.utils.startup_check import check_env_vars
check_env_vars()

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing SQLite pilot database...")
    init_db()
    logger.info("Database initialized successfully.")
    yield

# Initialize FastAPI App
app = FastAPI(
    title="Multilingual Voice Calling Agent API",
    description="Production-ready voice agent backend for Exotel + Sarvam AI",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS (restrict via CORS_ORIGINS env var in production)
cors_origins_env = os.getenv("CORS_ORIGINS", "").strip()
cors_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()] if cors_origins_env else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global campaign state
campaign_status = {
    "status": "idle", # "idle", "running", "completed"
    "total": 0,
    "processed": 0,
    "success": 0,
    "failed": 0,
    "details": []
}

async def run_campaign_task(customers: list):
    global campaign_status
    campaign_status["status"] = "running"
    campaign_status["total"] = len(customers)
    campaign_status["processed"] = 0
    campaign_status["success"] = 0
    campaign_status["failed"] = 0
    campaign_status["details"] = []
    
    from src.telephony.outbound_caller import OutboundCaller
    caller = OutboundCaller()
    
    for cust in customers:
        if campaign_status["status"] != "running":
            break
            
        phone = cust.get("phone")
        name = cust.get("name", "Customer")
        prod = cust.get("product_interest")
        c_type = cust.get("call_type", "lead_followup")
        
        try:
            result = await caller.initiate_call(
                customer_number=phone,
                customer_name=name,
                product_interest=prod,
                call_type=c_type
            )
            if result.get("success"):
                campaign_status["success"] += 1
                campaign_status["details"].append({
                    "phone": phone,
                    "name": name,
                    "status": "success",
                    "call_sid": result["call_sid"]
                })
            else:
                campaign_status["failed"] += 1
                campaign_status["details"].append({
                    "phone": phone,
                    "name": name,
                    "status": "failed",
                    "error": result.get("error")
                })
        except Exception as e:
            campaign_status["failed"] += 1
            campaign_status["details"].append({
                "phone": phone,
                "name": name,
                "status": "error",
                "error": str(e)
            })
        
        campaign_status["processed"] += 1
        await asyncio.sleep(1.0)
        
    campaign_status["status"] = "completed"

# Serve the dashboard page
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    template_path = Path(__file__).parent / "templates" / "dashboard.html"
    if not template_path.exists():
        # Fallback inline minimal HTML if file is missing
        return HTMLResponse("<h1>Dashboard Not Found</h1><p>Ensure template exists in templates/dashboard.html</p>", status_code=404)
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()

# ---------------------------------------------------------------------------
# Health check helpers
# ---------------------------------------------------------------------------

async def _check_sarvam() -> dict:
    """Check if Sarvam AI API is reachable via a lightweight HEAD request."""
    key = settings.SARVAM_API_KEY
    if not key or "mock_" in key or key == "your_sarvam_api_key":
        return {"status": "misconfigured", "detail": "API key not set"}
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.head("https://api.sarvam.ai", headers={"api-subscription-key": key})
        return {"status": "ok", "http_status": r.status_code}
    except Exception as e:
        return {"status": "unreachable", "detail": str(e)}


async def _check_groq() -> dict:
    """Check that a Groq API key is configured and the API is reachable."""
    key = settings.GROQ_API_KEY
    if not key or "mock_" in key or key == "your_groq_api_key":
        return {"status": "misconfigured", "detail": "GROQ_API_KEY not set"}
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {key}"},
            )
        if r.status_code == 200:
            return {"status": "ok"}
        return {"status": "auth_error", "http_status": r.status_code}
    except Exception as e:
        return {"status": "unreachable", "detail": str(e)}


def _check_database() -> dict:
    """Verify SQLite DB file exists and is readable."""
    try:
        db_path = get_db_path()
        if not db_path.exists():
            return {"status": "missing", "path": str(db_path)}
        import sqlite3
        with sqlite3.connect(db_path) as conn:
            conn.execute("SELECT 1 FROM calls LIMIT 1")
        return {"status": "ok", "path": str(db_path)}
    except Exception as e:
        return {"status": "error", "detail": str(e)}

async def _check_gemini() -> dict:
    """Check that a Gemini API key is configured and the API is reachable."""
    key = settings.GEMINI_API_KEY
    if not key or "mock_" in key or key == "your_gemini_api_key":
        return {"status": "misconfigured", "detail": "GEMINI_API_KEY not set"}
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={key}"
        body = {
            "contents": [{"parts": [{"text": "Hello"}]}],
            "generationConfig": {"maxOutputTokens": 1}
        }
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.post(url, json=body)
        if r.status_code == 200:
            return {"status": "ok"}
        elif r.status_code == 429:
            return {"status": "quota_exhausted", "detail": "Rate limit / Quota exceeded (429)"}
        return {"status": "auth_error", "http_status": r.status_code, "detail": r.text[:200]}
    except Exception as e:
        return {"status": "unreachable", "detail": str(e)}


# Structured /health endpoint
@app.get("/health")
async def health_check():
    """
    Comprehensive health check that probes each external dependency.
    Returns HTTP 200 when critical services and at least one LLM are functional; HTTP 503 otherwise.
    """
    sarvam, gemini, groq, database = await asyncio.gather(
        _check_sarvam(),
        _check_gemini(),
        _check_groq(),
        asyncio.get_event_loop().run_in_executor(None, _check_database),
    )

    services = {
        "sarvam": sarvam,
        "gemini": gemini,
        "groq": groq,
        "database": database,
    }

    sarvam_ok = sarvam.get("status") == "ok"
    database_ok = database.get("status") == "ok"
    llm_ok = (gemini.get("status") == "ok") or (groq.get("status") == "ok")

    all_ok = sarvam_ok and database_ok and llm_ok
    overall = "healthy" if all_ok else "degraded"
    status_code = 200 if all_ok else 503

    return JSONResponse(
        status_code=status_code,
        content={"status": overall, "services": services},
    )


# Legacy shallow health endpoint (kept for backward compat)
@app.get("/api/health")
async def api_health():
    return {
        "status": "online",
        "service": "Voice Calling Agent Backend",
        "telephony": "Exotel (AgentStream WebSocket)",
        "languages": "Multilingual (Indian Code-Mixing natively supported)",
        "stt_engine": "Sarvam AI (saaras:v3)",
        "tts_engine": "Sarvam AI (bulbul:v3)"
    }

# Parse campaign excel file
@app.post("/api/campaign/parse")
async def parse_campaign_excel(
    file: UploadFile = File(...),
    default_call_type: str = Form("lead_followup"),
    default_product: str = Form(None)
):
    try:
        # Save file temporarily with sanitized filename to prevent path traversal
        temp_dir = (Path(settings.BASE_DIR) / "scratch").resolve()
        temp_dir.mkdir(exist_ok=True)
        safe_filename = Path(file.filename or "upload.xlsx").name
        temp_path = (temp_dir / safe_filename).resolve()
        if not temp_path.is_relative_to(temp_dir):
            raise HTTPException(status_code=400, detail="Invalid filename")
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Infer default call type from file name if default_call_type was not customized
        filename_lower = file.filename.lower()
        inferred_type = default_call_type
        if default_call_type == "lead_followup":
            if "marketing" in filename_lower or "promo" in filename_lower:
                inferred_type = "marketing"
            elif "support" in filename_lower or "service" in filename_lower:
                inferred_type = "support"
            elif "dealer" in filename_lower or "recruit" in filename_lower or "partner" in filename_lower:
                inferred_type = "dealer_recruitment"
                
        # Parse Excel using helper
        from scripts.bulk_outbound_caller import parse_excel_file
        customers = parse_excel_file(str(temp_path), default_call_type=inferred_type, default_product=default_product)
        
        # Clean up file
        if temp_path.exists():
            os.remove(temp_path)
            
        return {
            "success": True,
            "filename": file.filename,
            "inferred_call_type": inferred_type,
            "count": len(customers),
            "customers": customers
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse Excel file: {str(e)}")

# Start campaign execution
@app.post("/api/campaign/start")
async def start_campaign(
    payload: dict,
    background_tasks: BackgroundTasks
):
    global campaign_status
    if campaign_status["status"] == "running":
        raise HTTPException(status_code=400, detail="A campaign is already running.")
        
    customers = payload.get("customers", [])
    if not customers:
        raise HTTPException(status_code=400, detail="No customer list provided.")
        
    # Start campaign task in the background
    background_tasks.add_task(run_campaign_task, customers)
    return {"success": True, "message": "Campaign started in background."}

# Get campaign status
@app.get("/api/campaign/status")
async def get_campaign_status():
    global campaign_status
    return campaign_status

# Single outbound call bridge (for WhatsApp chatbot / CRM triggers)
@app.post("/api/calls/outbound")
async def trigger_single_outbound_call(
    payload: dict,
    x_bot_secret: str | None = Header(default=None),
):
    expected_secret = os.getenv("VOICE_BRIDGE_SECRET") or os.getenv("WHATSAPP_APP_SECRET")
    if expected_secret and x_bot_secret != expected_secret:
        raise HTTPException(status_code=401, detail="Unauthorized bridge access")

    phone = str(payload.get("phone") or "").strip()
    if not phone:
        raise HTTPException(status_code=400, detail="'phone' is required")

    name = str(payload.get("name") or "Customer").strip()
    product_interest = payload.get("product_interest")
    call_type = str(payload.get("call_type") or "lead_followup").strip()

    from src.telephony.outbound_caller import OutboundCaller
    caller = OutboundCaller()
    result = await caller.initiate_call(
        customer_number=phone,
        customer_name=name,
        product_interest=product_interest,
        call_type=call_type,
    )
    if not result.get("success"):
        raise HTTPException(status_code=502, detail=result.get("error") or "Call initiation failed")
    return {"success": True, "call_sid": result.get("call_sid"), "phone": phone}


# Get recent calls list
@app.get("/api/calls/recent")
async def get_recent_calls_api(limit: int = 50):
    from src.storage.database import get_recent_calls
    return get_recent_calls(limit=limit)

# Endpoint for QA review of call transcripts and outcomes
@app.get("/calls/{call_sid}")
async def get_call_history(call_sid: str):
    """
    Get full transcript, detected languages, duration, and metrics for a specific call.
    """
    logs = get_call_logs(call_sid)
    if not logs:
        raise HTTPException(status_code=404, detail="Call record not found.")
    return logs

# Register Router Modules
app.include_router(webhook_router)
app.include_router(ws_router)
app.include_router(meta_router)

if __name__ == "__main__":
    logger.info(f"Starting server on {settings.HOST}:{settings.PORT}")
    uvicorn.run(
        "src.api.main:app", 
        host=settings.HOST, 
        port=settings.PORT, 
        reload=True
    )
