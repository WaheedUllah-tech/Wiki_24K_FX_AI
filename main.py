#!/usr/bin/env python3
"""
Wiki_24K_FX_AI - Main Entry Point

Launches FastAPI backend and Streamlit frontend in parallel.
Graceful shutdown on SIGINT/SIGTERM.
"""

from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from loguru import logger

# Load environment first
from dotenv import load_dotenv
load_dotenv()

# Configuration
FASTAPI_HOST = os.getenv("FASTAPI_HOST", "0.0.0.0")
FASTAPI_PORT = int(os.getenv("FASTAPI_PORT", "8000"))
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", "8501"))

PROJECT_ROOT = Path(__file__).parent
FASTAPI_SCRIPT = PROJECT_ROOT / "fast_api_server.py"
STREAMLIT_SCRIPT = PROJECT_ROOT / "app_ui.py"

# Global process handles
fastapi_process: subprocess.Popen | None = None
streamlit_process: subprocess.Popen | None = None
shutdown_event = threading.Event()


def check_dependencies() -> bool:
    """Verify all required packages are installed."""
    required_packages = {
        "google.genai": "google-genai",
        "openai": "openai",
        "streamlit": "streamlit",
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "loguru": "loguru",
        "dotenv": "python-dotenv",
        "PIL": "pillow",
        "plotly": "plotly",
        "requests": "requests",
        "pandas": "pandas",
        "pydantic": "pydantic",
        "httpx": "httpx",
        "tenacity": "tenacity",
        "orjson": "orjson",
    }

    missing = []
    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing.append(package_name)

    if missing:
        logger.error(f"Missing packages: {', '.join(missing)}")
        logger.error(f"Install with: pip install {' '.join(missing)}")
        return False

    logger.info("All dependencies verified ✓")
    return True


def wait_for_fastapi_health(timeout: int = 30) -> bool:
    """Poll FastAPI /health endpoint until ready."""
    import requests

    url = f"http://{FASTAPI_HOST}:{FASTAPI_PORT}/health"
    start = time.time()

    logger.info(f"Waiting for FastAPI at {url}...")

    while time.time() - start < timeout:
        if shutdown_event.is_set():
            return False
        try:
            resp = requests.get(url, timeout=2)
            if resp.status_code == 200:
                data = resp.json()
                logger.info(f"FastAPI healthy: {data.get('status')} | Providers: {data.get('providers')}")
                return True
        except Exception:
            pass
        time.sleep(0.5)

    logger.error(f"FastAPI health check timeout after {timeout}s")
    return False


def start_fastapi() -> subprocess.Popen:
    """Start FastAPI server in background."""
    global fastapi_process

    cmd = [
        sys.executable, "-m", "uvicorn",
        "fast_api_server:app",
        "--host", FASTAPI_HOST,
        "--port", str(FASTAPI_PORT),
        "--log-level", "info",
    ]

    logger.info(f"Starting FastAPI: {' '.join(cmd)}")

    fastapi_process = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Log output in background thread
    def log_output():
        if fastapi_process and fastapi_process.stdout:
            for line in fastapi_process.stdout:
                if shutdown_event.is_set():
                    break
                logger.info(f"[FASTAPI] {line.rstrip()}")

    threading.Thread(target=log_output, daemon=True).start()

    return fastapi_process


def start_streamlit() -> subprocess.Popen:
    """Start Streamlit in main thread (blocking)."""
    global streamlit_process

    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(STREAMLIT_SCRIPT),
        "--server.port", str(STREAMLIT_PORT),
        "--server.address", "localhost",
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]

    logger.info(f"Starting Streamlit: {' '.join(cmd)}")

    streamlit_process = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Log output
    if streamlit_process and streamlit_process.stdout:
        for line in streamlit_process.stdout:
            if shutdown_event.is_set():
                break
            logger.info(f"[STREAMLIT] {line.rstrip()}")

    return streamlit_process


def shutdown():
    """Graceful shutdown of both processes."""
    logger.info("Shutting down...")
    shutdown_event.set()

    global fastapi_process, streamlit_process

    for name, proc in [("FastAPI", fastapi_process), ("Streamlit", streamlit_process)]:
        if proc and proc.poll() is None:
            logger.info(f"Terminating {name} (PID: {proc.pid})...")
            try:
                proc.terminate()
                proc.wait(timeout=5)
                logger.info(f"{name} terminated")
            except subprocess.TimeoutExpired:
                logger.warning(f"{name} did not terminate gracefully, killing...")
                proc.kill()
                proc.wait()
                logger.info(f"{name} killed")


def signal_handler(signum, frame):
    """Handle shutdown signals."""
    logger.info(f"Received signal {signum}")
    shutdown()
    sys.exit(0)


def main():
    """Main entry point."""
    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    )

    logger.info("=" * 50)
    logger.info("Wiki_24K_FX_AI Starting")
    logger.info("=" * 50)

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    atexit.register(shutdown)

    # Start FastAPI in background
    start_fastapi()

    # Wait for FastAPI to be healthy
    if not wait_for_fastapi_health(timeout=30):
        logger.error("FastAPI failed to start properly")
        shutdown()
        sys.exit(1)

    logger.info(f"FastAPI ready at http://{FASTAPI_HOST}:{FASTAPI_PORT}")
    logger.info(f"Streamlit will be at http://localhost:{STREAMLIT_PORT}")

    # Start Streamlit (blocking)
    try:
        start_streamlit()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    finally:
        shutdown()

    logger.info("Wiki_24K_FX_AI stopped")


if __name__ == "__main__":
    main()