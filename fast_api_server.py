"""
FastAPI Server for Wiki_24K_FX_AI.

REST API endpoints for chart analysis, model management,
signal export, and MT5 bridge integration.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

from vision_analyzer import (
    VisionAnalyzer,
    ProviderType,
    ModelCapability,
    ChartAnalysis,
    TradeSetup,
    MarketStructure,
    KeyLevel,
    TradeAction,
    TrendDirection,
    MODEL_CATALOG,
    get_model_catalog,
    get_model_info,
    create_vision_analyzer_from_env,
)
from symbol_normalizer import normalize_symbol, is_supported_symbol, get_supported_symbols

# =====================================================================
# Configuration
# =====================================================================

# Load environment
from dotenv import load_dotenv
load_dotenv()

FASTAPI_HOST = os.getenv("FASTAPI_HOST", "0.0.0.0")
FASTAPI_PORT = int(os.getenv("FASTAPI_PORT", "8000"))

# Logs directory
LOGS_DIR = Path("./analysis_logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Exports directory
EXPORTS_DIR = Path("./exports")
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Supported timeframes
SUPPORTED_TIMEFRAMES = ["D1", "H4", "M15", "M1", "H1", "M30", "M5"]

# Global analyzer instance
analyzer: Optional[VisionAnalyzer] = None


# =====================================================================
# Request/Response Models
# =====================================================================

class HealthResponse(BaseModel):
    status: str = "ok"
    providers: List[str] = []
    default_provider: str
    timestamp: str


class AnalyzeRequest(BaseModel):
    symbol: str
    timeframe: str
    provider: Optional[str] = None
    model: Optional[str] = None


class AnalyzeResponse(BaseModel):
    success: bool
    analysis: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    log_id: Optional[str] = None


class ModelListResponse(BaseModel):
    models: List[Dict[str, Any]]
    total: int


class ModelTestRequest(BaseModel):
    provider: str
    model: str
    test_prompt: Optional[str] = "Test"


class ModelTestResponse(BaseModel):
    success: bool
    response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    latency_ms: int = 0


class UpdateKeysRequest(BaseModel):
    google_keys: Optional[List[str]] = None
    openai_keys: Optional[List[str]] = None
    openrouter_keys: Optional[List[str]] = None


class ExportRequest(BaseModel):
    limit: int = 100
    symbol: Optional[str] = None
    action: Optional[str] = None
    min_confidence: float = 0.0
    format: str = "json"  # json or csv


class TickerResponse(BaseModel):
    symbol: str
    bid: Optional[float] = None
    ask: Optional[float] = None
    spread: Optional[float] = None
    timestamp: str
    source: str = "simulated"


# =====================================================================
# FastAPI App
# =====================================================================

app = FastAPI(
    title="Wiki_24K_FX_AI API",
    description="Multi-provider AI chart analysis for trading",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# Startup / Shutdown
# =====================================================================

@app.on_event("startup")
async def startup_event():
    global analyzer
    try:
        analyzer = create_vision_analyzer_from_env()
        logger.info(f"Vision analyzer initialized with providers: {[p.value for p in analyzer.get_available_providers()]}")
    except Exception as e:
        logger.error(f"Failed to initialize analyzer: {e}")
        # Don't raise - let health endpoint show status


@app.on_event("shutdown")
async def shutdown_event():
    global analyzer
    if analyzer:
        analyzer.close()
        logger.info("Vision analyzer closed")


# =====================================================================
# Helper Functions
# =====================================================================

def save_analysis_log(analysis: ChartAnalysis) -> str:
    """Save analysis to log file and return log ID."""
    log_id = f"{analysis.timestamp.replace(':', '-').replace('.', '-')}_{uuid.uuid4().hex[:8]}"
    log_path = LOGS_DIR / f"{log_id}.json"

    log_data = analysis.model_dump()
    log_data["log_id"] = log_id

    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2, default=str)

    return log_id


def load_analysis_logs(limit: int = 100,
                       symbol: Optional[str] = None,
                       action: Optional[str] = None,
                       min_confidence: float = 0.0) -> List[Dict[str, Any]]:
    """Load analysis logs with filtering."""
    logs = []
    for log_file in sorted(LOGS_DIR.glob("*.json"), reverse=True)[:limit * 2]:
        try:
            with open(log_file) as f:
                data = json.load(f)

            # Apply filters
            if symbol and data.get("symbol", "").upper() != symbol.upper():
                continue
            if action:
                trade_setup = data.get("trade_setup", {})
                if isinstance(trade_setup, dict):
                    if trade_setup.get("bias", "").lower() != action.lower():
                        continue
            if min_confidence > 0:
                trade_setup = data.get("trade_setup", {})
                if isinstance(trade_setup, dict):
                    if trade_setup.get("confidence", 0) < min_confidence:
                        continue

            logs.append(data)
            if len(logs) >= limit:
                break
        except Exception as e:
            logger.warning(f"Failed to load log {log_file}: {e}")

    return logs


def export_signals_to_json(logs: List[Dict[str, Any]], output_path: Path):
    """Export signals to JSON format for MT5 EA consumption."""
    export_data = {
        "exported_at": datetime.utcnow().isoformat() + "Z",
        "count": len(logs),
        "signals": []
    }

    for log in logs:
        trade_setup = log.get("trade_setup", {})
        if not isinstance(trade_setup, dict):
            continue

        signal = {
            "log_id": log.get("log_id"),
            "symbol": log.get("symbol"),
            "timeframe": log.get("timeframe"),
            "provider": log.get("provider"),
            "model": log.get("model"),
            "timestamp": log.get("timestamp"),
            "action": trade_setup.get("bias"),
            "entry_zone": trade_setup.get("entry_zone"),
            "stop_loss": trade_setup.get("stop_loss"),
            "take_profits": trade_setup.get("take_profits"),
            "risk_reward": trade_setup.get("risk_reward_ratio"),
            "confidence": trade_setup.get("confidence"),
            "rationale": trade_setup.get("rationale"),
        }
        export_data["signals"].append(signal)

    with open(output_path, "w") as f:
        json.dump(export_data, f, indent=2, default=str)


def export_signals_to_csv(logs: List[Dict[str, Any]], output_path: Path):
    """Export signals to CSV format."""
    import csv

    fieldnames = [
        "log_id", "symbol", "timeframe", "provider", "model", "timestamp",
        "action", "entry_low", "entry_high", "stop_loss",
        "tp1", "tp2", "tp3", "risk_reward", "confidence", "rationale"
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for log in logs:
            trade_setup = log.get("trade_setup", {})
            if not isinstance(trade_setup, dict):
                continue

            entry_zone = trade_setup.get("entry_zone", [0, 0])
            take_profits = trade_setup.get("take_profits", [])

            row = {
                "log_id": log.get("log_id"),
                "symbol": log.get("symbol"),
                "timeframe": log.get("timeframe"),
                "provider": log.get("provider"),
                "model": log.get("model"),
                "timestamp": log.get("timestamp"),
                "action": trade_setup.get("bias"),
                "entry_low": entry_zone[0] if len(entry_zone) > 0 else 0,
                "entry_high": entry_zone[1] if len(entry_zone) > 1 else 0,
                "stop_loss": trade_setup.get("stop_loss", 0),
                "tp1": take_profits[0] if len(take_profits) > 0 else 0,
                "tp2": take_profits[1] if len(take_profits) > 1 else 0,
                "tp3": take_profits[2] if len(take_profits) > 2 else 0,
                "risk_reward": trade_setup.get("risk_reward_ratio", 0),
                "confidence": trade_setup.get("confidence", 0),
                "rationale": trade_setup.get("rationale", ""),
            }
            writer.writerow(row)


# =====================================================================
# API Endpoints
# =====================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    providers = []
    default_provider = "none"
    if analyzer:
        providers = [p.value for p in analyzer.get_available_providers()]
        default_provider = analyzer.default_provider.value

    return HealthResponse(
        status="ok" if analyzer else "degraded",
        providers=providers,
        default_provider=default_provider,
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


@app.post("/analyze-chart", response_model=AnalyzeResponse)
async def analyze_chart(
    file: UploadFile = File(...),
    symbol: str = Form(...),
    timeframe: str = Form(...),
    provider: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
):
    """
    Analyze a chart image.

    - **file**: Chart image (PNG, JPG, WebP)
    - **symbol**: Trading symbol (e.g., XAUUSD, EURUSD)
    - **timeframe**: Chart timeframe (D1, H4, M15, M1)
    - **provider**: Optional provider override (google, openai, openrouter)
    - **model**: Optional model override
    """
    if not analyzer:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")

    # Validate symbol
    normalized_symbol = normalize_symbol(symbol)
    if not is_supported_symbol(normalized_symbol):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported symbol: {symbol}. Supported: {get_supported_symbols()}"
        )

    # Validate timeframe
    if timeframe.upper() not in SUPPORTED_TIMEFRAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported timeframe: {timeframe}. Supported: {SUPPORTED_TIMEFRAMES}"
        )

    # Validate provider
    provider_enum = None
    if provider:
        try:
            provider_enum = ProviderType(provider.lower())
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid provider: {provider}")

    if provider_enum and provider_enum not in analyzer.get_available_providers():
        raise HTTPException(
            status_code=400,
            detail=f"Provider {provider} not configured. Available: {[p.value for p in analyzer.get_available_providers()]}"
        )

    # Read image
    try:
        image_bytes = await file.read()
        # Basic validation
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty image file")
        if len(image_bytes) > 20 * 1024 * 1024:  # 20MB limit
            raise HTTPException(status_code=400, detail="Image too large (max 20MB)")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {e}")

    # Analyze
    try:
        analysis = analyzer.analyze_chart(
            image_bytes=image_bytes,
            symbol=normalized_symbol,
            timeframe=timeframe.upper(),
            provider=provider_enum,
            model=model,
        )

        # Save log
        log_id = save_analysis_log(analysis)

        return AnalyzeResponse(
            success=True,
            analysis=analysis.model_dump(),
            log_id=log_id,
        )

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        return AnalyzeResponse(
            success=False,
            error=str(e),
        )


@app.get("/ticker/{symbol}", response_model=TickerResponse)
async def get_ticker(symbol: str):
    """Get current ticker for symbol (simulated for demo)."""
    normalized = normalize_symbol(symbol)
    if not is_supported_symbol(normalized):
        raise HTTPException(status_code=404, detail=f"Symbol not supported: {symbol}")

    # Simulated prices (replace with real MT5/data feed integration)
    import random
    base_prices = {
        "XAUUSD": 2350.0,
        "XAGUSD": 28.5,
        "EURUSD": 1.0850,
        "GBPUSD": 1.2650,
        "USDJPY": 150.25,
        "USDCAD": 1.3650,
        "BTCUSD": 65000.0,
    }

    base = base_prices.get(normalized, 1.0)
    spread = base * 0.0002
    bid = base + random.uniform(-spread, spread)
    ask = bid + spread

    return TickerResponse(
        symbol=normalized,
        bid=round(bid, 5),
        ask=round(ask, 5),
        spread=round(spread, 5),
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


@app.get("/tickers", response_model=List[TickerResponse])
async def get_all_tickers():
    """Get tickers for all supported symbols."""
    results = []
    for symbol in get_supported_symbols():
        results.append(await get_ticker(symbol))
    return results


@app.get("/models", response_model=ModelListResponse)
async def list_models(
    provider: Optional[str] = Query(None),
    capability: Optional[str] = Query(None),
    free_only: bool = Query(False),
    vision_required: bool = Query(True),
):
    """List available models with filtering."""
    provider_enum = None
    if provider:
        try:
            provider_enum = ProviderType(provider.lower())
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid provider: {provider}")

    capability_enum = None
    if capability:
        try:
            capability_enum = ModelCapability(capability.lower())
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid capability: {capability}")

    models = get_model_catalog(
        provider=provider_enum,
        capability=capability_enum,
        free_only=free_only,
        vision_required=vision_required,
    )

    return ModelListResponse(
        models=[m.__dict__ for m in models],
        total=len(models),
    )


@app.get("/models/{model_id}")
async def get_model(model_id: str):
    """Get detailed model information."""
    model = get_model_info(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    return model.__dict__


@app.post("/test-model", response_model=ModelTestResponse)
async def test_model(request: ModelTestRequest):
    """Test a model with a simple prompt."""
    if not analyzer:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")

    try:
        provider_enum = ProviderType(request.provider.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid provider: {request.provider}")

    if provider_enum not in analyzer.get_available_providers():
        raise HTTPException(status_code=400, detail=f"Provider not configured: {request.provider}")

    # Create a minimal test image (1x1 pixel)
    from PIL import Image
    from io import BytesIO
    test_img = Image.new("RGB", (100, 100), color="white")
    buffer = BytesIO()
    test_img.save(buffer, format="PNG")
    test_bytes = buffer.getvalue()

    import time
    start = time.time()
    try:
        # Use a simple test prompt
        test_prompt = request.test_prompt or "Return JSON: {\"test\": \"ok\"}"
        raw_response, fallback_used = analyzer.providers[provider_enum].analyze(
            test_bytes, request.model, test_prompt
        )
        latency = int((time.time() - start) * 1000)

        return ModelTestResponse(
            success=True,
            response=raw_response,
            latency_ms=latency,
        )
    except Exception as e:
        latency = int((time.time() - start) * 1000)
        return ModelTestResponse(
            success=False,
            error=str(e),
            latency_ms=latency,
        )


@app.post("/update-keys")
async def update_keys(request: UpdateKeysRequest):
    """Update API keys at runtime."""
    if not analyzer:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")

    analyzer.update_keys(
        google_keys=request.google_keys,
        openai_keys=request.openai_keys,
        openrouter_keys=request.openrouter_keys,
    )

    return {
        "success": True,
        "providers": [p.value for p in analyzer.get_available_providers()],
        "default_provider": analyzer.default_provider.value,
    }


@app.get("/logs")
async def list_logs(
    limit: int = Query(100, ge=1, le=1000),
    symbol: Optional[str] = Query(None),
    action: Optional[str] = Query(None),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
):
    """List analysis logs with filtering."""
    logs = load_analysis_logs(limit, symbol, action, min_confidence)
    return {"logs": logs, "count": len(logs)}


@app.get("/logs/{log_id}")
async def get_log(log_id: str):
    """Get a specific analysis log by ID."""
    for log_file in LOGS_DIR.glob(f"*{log_id}*.json"):
        try:
            with open(log_file) as f:
                return json.load(f)
        except Exception:
            pass
    raise HTTPException(status_code=404, detail=f"Log not found: {log_id}")


@app.delete("/logs/{log_id}")
async def delete_log(log_id: str):
    """Delete a specific analysis log."""
    for log_file in LOGS_DIR.glob(f"*{log_id}*.json"):
        try:
            log_file.unlink()
            return {"success": True, "deleted": log_id}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to delete: {e}")
    raise HTTPException(status_code=404, detail=f"Log not found: {log_id}")


@app.post("/export")
async def export_signals(request: ExportRequest):
    """Export signals to JSON or CSV for MT5 bridge."""
    logs = load_analysis_logs(
        limit=request.limit,
        symbol=request.symbol,
        action=request.action,
        min_confidence=request.min_confidence,
    )

    if request.format.lower() == "csv":
        output_path = EXPORTS_DIR / f"signals_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
        export_signals_to_csv(logs, output_path)
        media_type = "text/csv"
    else:
        output_path = EXPORTS_DIR / f"signals_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        export_signals_to_json(logs, output_path)
        media_type = "application/json"

    return FileResponse(
        path=output_path,
        media_type=media_type,
        filename=output_path.name,
    )


@app.get("/export/json")
async def export_json_get(
    limit: int = Query(100, ge=1, le=1000),
    symbol: Optional[str] = Query(None),
    action: Optional[str] = Query(None),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
):
    """GET endpoint for JSON export (MT5 EA friendly)."""
    logs = load_analysis_logs(limit, symbol, action, min_confidence)

    export_data = {
        "exported_at": datetime.utcnow().isoformat() + "Z",
        "count": len(logs),
        "signals": []
    }

    for log in logs:
        trade_setup = log.get("trade_setup", {})
        if not isinstance(trade_setup, dict):
            continue

        signal = {
            "log_id": log.get("log_id"),
            "symbol": log.get("symbol"),
            "timeframe": log.get("timeframe"),
            "provider": log.get("provider"),
            "model": log.get("model"),
            "timestamp": log.get("timestamp"),
            "action": trade_setup.get("bias"),
            "entry_zone": trade_setup.get("entry_zone"),
            "stop_loss": trade_setup.get("stop_loss"),
            "take_profits": trade_setup.get("take_profits"),
            "risk_reward": trade_setup.get("risk_reward_ratio"),
            "confidence": trade_setup.get("confidence"),
            "rationale": trade_setup.get("rationale"),
        }
        export_data["signals"].append(signal)

    return JSONResponse(content=export_data)


@app.get("/symbols")
async def list_symbols():
    """List all supported trading symbols."""
    return {
        "symbols": get_supported_symbols(),
        "variants": {
            "XAUUSD": ["XAUUSD", "XAUUSD.x", "XAUUSD.m", "GOLD", "XAU/USD"],
            "XAGUSD": ["XAGUSD", "XAGUSD.x", "XAGUSD.m", "SILVER", "XAG/USD"],
            "EURUSD": ["EURUSD", "EURUSD.x", "EUR/USD"],
            "GBPUSD": ["GBPUSD", "GBPUSD.x", "GBP/USD"],
            "USDJPY": ["USDJPY", "USDJPY.x", "USD/JPY"],
            "USDCAD": ["USDCAD", "USDCAD.x", "USD/CAD"],
            "BTCUSD": ["BTCUSD", "BTCUSD.x", "BTC/USD", "BITCOIN"],
        },
        "timeframes": SUPPORTED_TIMEFRAMES,
    }


# =====================================================================
# Main Entry Point
# =====================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "fast_api_server:app",
        host=FASTAPI_HOST,
        port=FASTAPI_PORT,
        reload=False,
        log_level="info",
    )