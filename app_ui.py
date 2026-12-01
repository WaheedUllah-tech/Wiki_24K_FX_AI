"""
Streamlit UI for Wiki_24K_FX_AI.

Mobile-responsive dark theme trading dashboard with:
- Live chart analyzer (camera/upload, multi-timeframe, multi-provider)
- Model & API settings (provider tabs, key management, model catalog)
- Signal history & logs (interactive table, Plotly charts, detail view)
- JSON Exporter & MT5 Bridge (filterable export, MQL5 integration)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from loguru import logger
from PIL import Image

from vision_analyzer import (
    VisionAnalyzer,
    ProviderType,
    ModelCapability,
    ChartAnalysis,
    TradeAction,
    TrendDirection,
    MODEL_CATALOG,
    get_model_catalog,
    get_model_info,
    create_vision_analyzer_from_env,
)
from symbol_normalizer import normalize_symbol, is_supported_symbol, get_supported_symbols

# =====================================================================
# Page Configuration
# =====================================================================

st.set_page_config(
    page_title="Wiki_24K_FX_AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# Custom CSS - Dark Theme, Mobile Responsive
# =====================================================================

DARK_CSS = """
<style>
/* =====================================================================
   CSS Variables - Dark Theme
   ===================================================================== */
:root {
    --bg-primary: #0e1117;
    --bg-secondary: #161b22;
    --bg-tertiary: #21262d;
    --bg-card: #1c2128;
    --border-color: #30363d;
    --text-primary: #e6edf3;
    --text-secondary: #8b949e;
    --text-muted: #6e7681;
    --accent-green: #00FF7F;
    --accent-green-dim: #00cc66;
    --accent-red: #FF4444;
    --accent-amber: #FFB800;
    --accent-blue: #58A6FF;
    --accent-purple: #A371F7;
    --font-mono: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
    --shadow-md: 0 4px 6px rgba(0,0,0,0.4);
    --shadow-lg: 0 10px 25px rgba(0,0,0,0.5);
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 16px;
}

/* =====================================================================
   Global Styles
   ===================================================================== */
.stApp {
    background-color: var(--bg-primary);
    color: var(--text-primary);
    font-family: var(--font-sans);
}

.main .block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    max-width: 100%;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* =====================================================================
   Typography
   ===================================================================== */
h1, h2, h3, h4, h5, h6 {
    font-family: var(--font-sans);
    font-weight: 600;
    color: var(--text-primary);
}

code, .stCode, pre {
    font-family: var(--font-mono) !important;
    font-size: 0.85rem;
}

.signal-metric {
    font-family: var(--font-mono);
    font-size: 1.1rem;
    font-weight: 600;
}

/* =====================================================================
   Top Bar
   ===================================================================== */
.top-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.75rem 1rem;
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border-color);
    border-radius: var(--radius-md) var(--radius-md) 0 0;
    margin: -1rem -1rem 1rem -1rem;
    position: sticky;
    top: 0;
    z-index: 100;
}

.top-bar-title {
    font-family: var(--font-mono);
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--accent-green);
    letter-spacing: 0.5px;
}

.status-indicators {
    display: flex;
    gap: 1rem;
    align-items: center;
}

.status-dot {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.8rem;
    font-family: var(--font-mono);
    padding: 0.25rem 0.6rem;
    border-radius: 999px;
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
}

.status-dot.online { border-color: var(--accent-green); color: var(--accent-green); }
.status-dot.offline { border-color: var(--accent-red); color: var(--accent-red); }
.status-dot.degraded { border-color: var(--accent-amber); color: var(--accent-amber); }

.status-dot::before {
    content: '';
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
}

/* =====================================================================
   Cards & Containers
   ===================================================================== */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 1.25rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow-sm);
}

.card-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* =====================================================================
   Buttons
   ===================================================================== */
.stButton > button {
    background: var(--bg-tertiary) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    font-family: var(--font-sans) !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.25rem !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    border-color: var(--accent-green) !important;
    color: var(--accent-green) !important;
    box-shadow: 0 0 15px rgba(0, 255, 127, 0.2) !important;
}

.stButton > button[kind="primary"] {
    background: var(--accent-green) !important;
    color: var(--bg-primary) !important;
    border-color: var(--accent-green) !important;
    font-weight: 600 !important;
}

.stButton > button[kind="primary"]:hover {
    background: var(--accent-green-dim) !important;
    box-shadow: 0 0 20px rgba(0, 255, 127, 0.4) !important;
}

/* =====================================================================
   Inputs
   ===================================================================== */
.stSelectbox > div > div,
.stTextInput > div > div,
.stTextArea > div > div,
.stNumberInput > div > div {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

.stSelectbox > div > div:focus-within,
.stTextInput > div > div:focus-within,
.stTextArea > div > div:focus-within {
    border-color: var(--accent-green) !important;
    box-shadow: 0 0 0 2px rgba(0, 255, 127, 0.15) !important;
}

label, .stMarkdown label {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
}

/* =====================================================================
   Progress Steps
   ===================================================================== */
.progress-steps {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0;
    margin: 1rem 0;
    position: relative;
}

.progress-steps::before {
    content: '';
    position: absolute;
    top: 50%;
    left: 10%;
    right: 10%;
    height: 2px;
    background: var(--border-color);
    transform: translateY(-50%);
    z-index: 0;
}

.progress-step {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.35rem;
    position: relative;
    z-index: 1;
    flex: 1;
}

.step-circle {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--font-mono);
    font-size: 0.85rem;
    font-weight: 600;
    background: var(--bg-tertiary);
    border: 2px solid var(--border-color);
    color: var(--text-muted);
    transition: all 0.3s ease;
}

.progress-step.active .step-circle {
    background: var(--accent-green);
    border-color: var(--accent-green);
    color: var(--bg-primary);
    box-shadow: 0 0 15px rgba(0, 255, 127, 0.5);
}

.progress-step.completed .step-circle {
    background: var(--accent-green);
    border-color: var(--accent-green);
    color: var(--bg-primary);
}

.progress-step-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-align: center;
    white-space: nowrap;
}

.progress-step.active .progress-step-label,
.progress-step.completed .progress-step-label {
    color: var(--accent-green);
    font-weight: 500;
}

/* =====================================================================
   Signal Card
   ===================================================================== */
.signal-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin: 1rem 0;
}

.signal-card.buy { border-left: 4px solid var(--accent-green); }
.signal-card.sell { border-left: 4px solid var(--accent-red); }
.signal-card.wait { border-left: 4px solid var(--accent-amber); }

.signal-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border-color);
}

.signal-action {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.35rem 1rem;
    border-radius: var(--radius-md);
    font-family: var(--font-mono);
    font-weight: 600;
    font-size: 0.9rem;
}

.signal-action.buy { background: rgba(0, 255, 127, 0.15); color: var(--accent-green); }
.signal-action.sell { background: rgba(255, 68, 68, 0.15); color: var(--accent-red); }
.signal-action.wait { background: rgba(255, 184, 0, 0.15); color: var(--accent-amber); }

.signal-meta {
    display: flex;
    gap: 1.5rem;
    font-family: var(--font-mono);
    font-size: 0.8rem;
    color: var(--text-secondary);
}

.signal-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 1rem;
    margin-bottom: 1rem;
}

.signal-field {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 0.75rem;
}

.signal-field-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 0.25rem;
}

.signal-field-value {
    font-family: var(--font-mono);
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary);
}

.signal-rationale {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 1rem;
    font-size: 0.85rem;
    line-height: 1.6;
    color: var(--text-secondary);
    white-space: pre-wrap;
}

.risk-warning {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 1rem;
    background: rgba(255, 68, 68, 0.1);
    border: 1px solid rgba(255, 68, 68, 0.3);
    border-radius: var(--radius-md);
    color: var(--accent-red);
    font-size: 0.8rem;
    font-weight: 500;
    margin-top: 1rem;
}

/* =====================================================================
   Tables
   ===================================================================== */
.dataframe {
    font-family: var(--font-mono) !important;
    font-size: 0.8rem !important;
}

.dataframe th {
    background: var(--bg-tertiary) !important;
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
    border-bottom: 2px solid var(--border-color) !important;
}

.dataframe td {
    border-bottom: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
}

.dataframe tr:hover td {
    background: var(--bg-tertiary) !important;
}

/* =====================================================================
   Tabs
   ===================================================================== */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: var(--bg-secondary);
    border-radius: var(--radius-md);
    padding: 0.25rem;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border-radius: var(--radius-sm) !important;
    font-family: var(--font-sans) !important;
    font-weight: 500 !important;
    padding: 0.5rem 1rem !important;
}

.stTabs [aria-selected="true"] {
    background: var(--bg-tertiary) !important;
    color: var(--accent-green) !important;
    box-shadow: var(--shadow-sm) !important;
}

/* =====================================================================
   Expanders
   ===================================================================== */
.streamlit-expanderHeader {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}

.streamlit-expanderContent {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-top: none !important;
    border-radius: 0 0 var(--radius-md) var(--radius-md) !important;
}

/* =====================================================================
   Mobile Responsive
   ===================================================================== */
@media (max-width: 768px) {
    .main .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }

    .top-bar {
        padding: 0.5rem 0.75rem;
        margin: -1rem -0.75rem 1rem -0.75rem;
    }

    .top-bar-title {
        font-size: 1rem;
    }

    .status-indicators {
        gap: 0.5rem;
    }

    .status-dot {
        font-size: 0.7rem;
        padding: 0.2rem 0.5rem;
    }

    .card {
        padding: 1rem;
    }

    .signal-grid {
        grid-template-columns: 1fr 1fr;
    }

    .progress-step-label {
        font-size: 0.6rem;
    }

    .step-circle {
        width: 28px;
        height: 28px;
        font-size: 0.75rem;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0.4rem 0.75rem !important;
        font-size: 0.85rem !important;
    }
}

@media (max-width: 480px) {
    .signal-grid {
        grid-template-columns: 1fr;
    }

    .signal-meta {
        flex-direction: column;
        gap: 0.5rem;
    }
}

/* =====================================================================
   Animations
   ===================================================================== */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

@keyframes spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

.loading-spinner {
    display: inline-block;
    width: 16px;
    height: 16px;
    border: 2px solid var(--border-color);
    border-top-color: var(--accent-green);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
}

.scan-animation {
    position: relative;
    overflow: hidden;
}

.scan-animation::after {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: linear-gradient(
        to bottom,
        transparent 40%,
        rgba(0, 255, 127, 0.1) 50%,
        transparent 60%
    );
    animation: scan 2s linear infinite;
    pointer-events: none;
}

@keyframes scan {
    0% { transform: translateY(-100%); }
    100% { transform: translateY(100%); }
}

/* =====================================================================
   JSON Viewer
   ===================================================================== */
.json-viewer {
    background: #0d1117;
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 1rem;
    font-family: var(--font-mono);
    font-size: 0.8rem;
    max-height: 500px;
    overflow: auto;
    color: #e6edf3;
}

.json-key { color: #79c0ff; }
.json-string { color: #a5d6ff; }
.json-number { color: #00FF7F; }
.json-boolean { color: #ff7b72; }
.json-null { color: #8b949e; }

/* =====================================================================
   Camera Input
   ===================================================================== */
.stCameraInput > div {
    border-radius: var(--radius-lg) !important;
    border: 2px dashed var(--border-color) !important;
}

.stCameraInput > div:hover {
    border-color: var(--accent-green) !important;
}
</style>
"""

st.markdown(DARK_CSS, unsafe_allow_html=True)


# =====================================================================
# Session State Initialization
# =====================================================================

def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "analyzer": None,
        "analysis_result": None,
        "analysis_error": None,
        "analysis_in_progress": False,
        "progress_step": 0,
        "scan_animation": False,
        "logs_cache": [],
        "selected_log": None,
        "api_status": {"api": "unknown", "providers": {}},
        "model_catalog": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_analyzer() -> Optional[VisionAnalyzer]:
    """Get or create analyzer instance."""
    if st.session_state.analyzer is None:
        try:
            st.session_state.analyzer = create_vision_analyzer_from_env()
            logger.info("Analyzer created from env")
        except Exception as e:
            logger.error(f"Failed to create analyzer: {e}")
            st.session_state.analyzer = None
    return st.session_state.analyzer


# =====================================================================
# Utility Functions
# =====================================================================

def render_top_bar():
    """Render top status bar."""
    analyzer = st.session_state.analyzer
    providers = []
    default_provider = "none"
    if analyzer:
        providers = [p.value for p in analyzer.get_available_providers()]
        default_provider = analyzer.default_provider.value

    # Determine statuses
    api_status = "online" if analyzer else "offline"
    provider_statuses = {}
    for p in ProviderType:
        provider_statuses[p.value] = "online" if analyzer and p in analyzer.get_available_providers() else "offline"

    provider_badges = "".join([
        f'<span class="status-dot {provider_statuses.get(p, "offline")}">{p.upper()}</span>'
        for p in ["google", "openai", "openrouter"]
    ])

    st.markdown(f"""
    <div class="top-bar">
        <div class="top-bar-title">Wiki_24K_FX_AI</div>
        <div class="status-indicators">
            <span class="status-dot {api_status}">API</span>
            {provider_badges}
            <span class="status-dot {'online' if default_provider != 'none' else 'offline'}">{default_provider.upper()}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_progress_steps(current_step: int):
    """Render 4-step progress pipeline."""
    steps = [
        ("1", "Image\nProcessing"),
        ("2", "Model\nInference"),
        ("3", "Signal\nExtraction"),
        ("4", "Validation"),
    ]

    html = '<div class="progress-steps">'
    for i, (num, label) in enumerate(steps):
        status = ""
        if i < current_step:
            status = "completed"
        elif i == current_step:
            status = "active"
        html += f"""<div
             class="progress-step {status}"><div
             class="step-circle">{num}</div><div
             class="progress-step-label">{label}</
        div</div>
        """
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_signal_card(analysis: ChartAnalysis):
    """Render signal card with trade setup."""
    trade = analysis.trade_setup
    action_class = trade.bias.value.lower()

    # Determine colors
    if trade.bias == TradeAction.BUY:
        action_label = "📈 BUY"
        action_class = "buy"
    elif trade.bias == TradeAction.SELL:
        action_label = "📉 SELL"
        action_class = "sell"
    else:
        action_label = "⏸ WAIT"
        action_class = "wait"

    # Trend emoji
    trend_emoji = {
        TrendDirection.BULLISH: "📈",
        TrendDirection.BEARISH: "📉",
        TrendDirection.RANGING: "↔️",
        TrendDirection.UNKNOWN: "❓",
    }.get(analysis.market_structure.trend, "❓")

    # Structure tags
    structure_tags = []
    if analysis.market_structure.higher_highs: structure_tags.append("HH")
    if analysis.market_structure.higher_lows: structure_tags.append("HL")
    if analysis.market_structure.lower_highs: structure_tags.append("LH")
    if analysis.market_structure.lower_lows: structure_tags.append("LL")
    if analysis.market_structure.bos_detected: structure_tags.append("BOS")
    if analysis.market_structure.choch_detected: structure_tags.append("CHoCH")

    entry_low, entry_high = trade.entry_zone
    tp1 = trade.take_profits[0] if len(trade.take_profits) > 0 else 0
    tp2 = trade.take_profits[1] if len(trade.take_profits) > 1 else 0
    tp3 = trade.take_profits[2] if len(trade.take_profits) > 2 else 0

    html = f"""
    <div class="signal-card {action_class}">
        <div class="signal-header">
            <div class="signal-action {action_class}">{action_label}</div>
            <div class="signal-meta">
                <span>{analysis.symbol} | {analysis.timeframe}</span>
                <span>{trend_emoji} {analysis.market_structure.trend.value.upper()}</span>
                <span>{' · '.join(structure_tags) if structure_tags else '—'}</span>
            </div>
        </div>

        <div class="signal-grid">
            <div class="signal-field">
                <div class="signal-field-label">Entry Zone</div>
                <div class="signal-field-value">{entry_low:.5f} – {entry_high:.5f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Stop Loss</div>
                <div class="signal-field-value">{trade.stop_loss:.5f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">TP1 (1:2+)</div>
                <div class="signal-field-value">{tp1:.5f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">TP2 (1:3+)</div>
                <div class="signal-field-value">{tp2:.5f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">TP3 (1:4+)</div>
                <div class="signal-field-value">{tp3:.5f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">R:R Ratio</div>
                <div class="signal-field-value">{trade.risk_reward_ratio:.2f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Confidence</div>
                <div class="signal-field-value">{trade.confidence:.0%}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Provider</div>
                <div class="signal-field-value">{analysis.provider.value.upper()}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Model</div>
                <div class="signal-field-value">{analysis.model}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Time</div>
                <div class="signal-field-value">{analysis.processing_time_ms}ms</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Fallback</div>
                <div class="signal-field-value">{'Yes' if analysis.fallback_used else 'No'}</div>
            </div>
        </div>

        <div class="signal-rationale">{trade.rationale}</div>

        <div class="risk-warning">
            ⚠️ This is AI-generated analysis for educational purposes. Not financial advice.
            Always verify with your own analysis and risk management.
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def image_to_bytes(image: Image.Image, max_dim: int = 2048) -> bytes:
    """Convert PIL image to optimized PNG bytes."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    if max(image.size) > max_dim:
        ratio = max_dim / max(image.size)
        new_size = (int(image.width * ratio), int(image.height * ratio))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def run_async(coro):
    """Run async coroutine in new event loop."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def fetch_api_health():
    """Fetch API health status."""
    try:
        resp = requests.get("http://localhost:8000/health", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {"status": "offline", "providers": [], "default_provider": "none"}


def fetch_models(provider: Optional[str] = None):
    """Fetch model catalog from API."""
    try:
        params = {}
        if provider:
            params["provider"] = provider
        resp = requests.get("http://localhost:8000/models", params=params, timeout=5)
        if resp.status_code == 200:
            return resp.json().get("models", [])
    except Exception:
        pass
    return []


def fetch_logs(limit=100, symbol=None, action=None, min_confidence=0.0):
    """Fetch analysis logs from API."""
    try:
        params = {"limit": limit}
        if symbol:
            params["symbol"] = symbol
        if action:
            params["action"] = action
        if min_confidence > 0:
            params["min_confidence"] = min_confidence
        resp = requests.get("http://localhost:8000/logs", params=params, timeout=5)
        if resp.status_code == 200:
            return resp.json().get("logs", [])
    except Exception:
        pass
    return []


def fetch_ticker(symbol: str):
    """Fetch ticker from API."""
    try:
        resp = requests.get(f"http://localhost:8000/ticker/{symbol}", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


# =====================================================================
# Tab 1: Live Chart Analyzer
# =====================================================================

def tab_live_analyzer():
    """Tab 1: Live Chart Analyzer."""
    analyzer = get_analyzer()

    if not analyzer:
        st.error("❌ No AI providers configured. Please add API keys in Settings tab.")
        return

    # Symbol & Timeframe Selectors
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1:
        symbol = st.selectbox(
            "Symbol",
            options=get_supported_symbols(),
            index=0,
            help="Trading instrument (broker variants auto-normalized)"
        )
    with col2:
        timeframe = st.selectbox(
            "Timeframe",
            options=["D1", "H4", "H1", "M30", "M15", "M5", "M1"],
            index=1,  # Default H4
        )
    with col3:
        provider_options = [p.value for p in analyzer.get_available_providers()]
        provider = st.selectbox(
            "Provider",
            options=provider_options,
            index=provider_options.index(analyzer.default_provider.value) if analyzer.default_provider.value in provider_options else 0,
        )
    with col4:
        # Get models for selected provider
        provider_enum = ProviderType(provider)
        models = get_model_catalog(provider=provider_enum, vision_required=True)
        model_options = [m.id for m in models]
        default_model = analyzer.providers[provider_enum].default_model
        model = st.selectbox(
            "Model",
            options=model_options,
            index=model_options.index(default_model) if default_model in model_options else 0,
            help="Vision-capable models only"
        )

    st.divider()

    # Image Input: Camera + Upload
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown('<div class="card-title">📷 Chart Input</div>', unsafe_allow_html=True)

        # Camera input
        camera_img = st.camera_input("Take chart photo", key="camera_input")

        # File uploader
        uploaded_file = st.file_uploader(
            "Or upload chart image",
            type=["png", "jpg", "jpeg", "webp"],
            key="file_uploader"
        )

        # Preview
        input_image = None
        if camera_img:
            input_image = Image.open(camera_img)
        elif uploaded_file:
            input_image = Image.open(uploaded_file)

        if input_image:
            st.image(input_image, caption=f"{symbol} {timeframe}", use_container_width=True)

            # Image info
            st.caption(f"📐 {input_image.size[0]}×{input_image.size[1]} • {input_image.mode} • {len(image_to_bytes(input_image))/1024:.1f} KB")

    with col_right:
        st.markdown('<div class="card-title">📊 Analysis Output</div>', unsafe_allow_html=True)

        # Progress steps
        if st.session_state.analysis_in_progress:
            render_progress_steps(st.session_state.progress_step)

        # Analyze button
        analyze_disabled = st.session_state.analysis_in_progress or input_image is None
        if st.button(
            "🔍 Analyze Chart",
            type="primary",
            disabled=analyze_disabled,
            use_container_width=True,
        ):
            if input_image:
                run_analysis(input_image, symbol, timeframe, provider_enum, model)

        # Results
        if st.session_state.analysis_result:
            render_signal_card(st.session_state.analysis_result)

        if st.session_state.analysis_error:
            st.error(f"❌ Analysis failed: {st.session_state.analysis_error}")

        # Clear button
        if st.session_state.analysis_result or st.session_state.analysis_error:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.analysis_result = None
                st.session_state.analysis_error = None
                st.session_state.progress_step = 0
                st.rerun()


def run_analysis(image: Image.Image, symbol: str, timeframe: str,
                 provider: ProviderType, model: str):
    """Run chart analysis asynchronously."""
    st.session_state.analysis_in_progress = True
    st.session_state.analysis_error = None
    st.session_state.progress_step = 0

    analyzer = st.session_state.analyzer

    try:
        # Step 1: Image processing
        st.session_state.progress_step = 0
        #st.rerun()

        image_bytes = image_to_bytes(image)

        # Step 2: Model inference
        st.session_state.progress_step = 1
        #st.rerun()

        # Run analysis
        analysis = analyzer.analyze_chart(
            image_bytes=image_bytes,
            symbol=symbol,
            timeframe=timeframe,
            provider=provider,
            model=model,
        )

        # Step 3: Signal extraction
        st.session_state.progress_step = 2
        #st.rerun()

        # Step 4: Validation (already done in analyzer)
        st.session_state.progress_step = 3
        #st.rerun()

        st.session_state.analysis_result = analysis
        st.session_state.analysis_in_progress = False
        st.rerun()

    except Exception as e:
        logger.error(f"Analysis error: {e}")
        st.session_state.analysis_error = str(e)
        st.session_state.analysis_in_progress = False
        st.rerun()


# =====================================================================
# Tab 2: Model & API Settings
# =====================================================================

def tab_model_settings():
    """Tab 2: Model & API Settings."""
    analyzer = get_analyzer()

    st.markdown('<div class="card-title">⚙️ Provider Configuration</div>', unsafe_allow_html=True)

    # Provider tabs
    provider_tabs = st.tabs(["🟢 Google Gemini", "🔵 OpenAI", "🟣 OpenRouter"])

    # Google Tab
    with provider_tabs[0]:
        render_google_settings(analyzer)

    # OpenAI Tab
    with provider_tabs[1]:
        render_openai_settings(analyzer)

    # OpenRouter Tab
    with provider_tabs[2]:
        render_openrouter_settings(analyzer)

    st.divider()

    # Model Catalog
    st.markdown('<div class="card-title">📋 Model Catalog</div>', unsafe_allow_html=True)
    render_model_catalog(analyzer)


def render_google_settings(analyzer: Optional[VisionAnalyzer]):
    """Render Google Gemini settings."""
    st.markdown("**API Keys** (auto-rotated on quota/rate-limit)")

    # Load from env for display
    import os
    for i in range(1, 4):
        key = os.getenv(f"GOOGLE_API_KEY_{i}", "")
        masked = key[:8] + "..." + key[-4:] if len(key) > 12 else "••••••••"
        st.text_input(
            f"GOOGLE_API_KEY_{i}",
            value=masked if key else "",
            type="password",
            disabled=True,
            help="Set in .env file. Leave empty to disable."
        )

    st.caption("Keys are loaded from .env. Update .env and restart, or use Update Keys below.")

    if analyzer and ProviderType.GOOGLE in analyzer.get_available_providers():
        provider = analyzer.providers[ProviderType.GOOGLE]
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"Default: `{provider.default_model}`")
        with col2:
            st.info(f"Fallback: `{provider.fallback_model}`")
        st.success(f"✅ {len(provider.api_keys)} key(s) loaded")
    else:
        st.warning("⚠️ No Google keys configured")

    # Test connection
    if st.button("🔍 Test Google Connection", key="test_google"):
        test_provider_connection(ProviderType.GOOGLE)


def render_openai_settings(analyzer: Optional[VisionAnalyzer]):
    """Render OpenAI settings."""
    st.markdown("**API Key**")

    import os
    key = os.getenv("OPENAI_API_KEY", "")
    masked = key[:8] + "..." + key[-4:] if len(key) > 12 else "••••••••"
    st.text_input(
        "OPENAI_API_KEY",
        value=masked if key else "",
        type="password",
        disabled=True,
        help="Set in .env file"
    )

    base_url = os.getenv("OPENAI_BASE_URL", "")
    if base_url:
        st.text_input("OPENAI_BASE_URL", value=base_url, disabled=True)

    if analyzer and ProviderType.OPENAI in analyzer.get_available_providers():
        provider = analyzer.providers[ProviderType.OPENAI]
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"Default: `{provider.default_model}`")
        with col2:
            st.info(f"Fallback: `{provider.fallback_model}`")
        st.success(f"✅ {len(provider.api_keys)} key(s) loaded")
    else:
        st.warning("⚠️ No OpenAI key configured")

    if st.button("🔍 Test OpenAI Connection", key="test_openai"):
        test_provider_connection(ProviderType.OPENAI)


def render_openrouter_settings(analyzer: Optional[VisionAnalyzer]):
    """Render OpenRouter settings."""
    st.markdown("**API Keys** (auto-rotated on rate-limit)")

    import os
    key = os.getenv("OPENROUTER_API_KEY", "")
    masked = key[:8] + "..." + key[-4:] if len(key) > 12 else "••••••••"
    st.text_input(
        "OPENROUTER_API_KEY",
        value=masked if key else "",
        type="password",
        disabled=True,
        help="Primary key from .env"
    )

    extra_keys = os.getenv("OPENROUTER_API_KEYS", "")
    if extra_keys:
        for i, k in enumerate(extra_keys.split(",")):
            k = k.strip()
            if k:
                masked = k[:8] + "..." + k[-4:] if len(k) > 12 else "••••••••"
                st.text_input(f"Extra Key {i+1}", value=masked, type="password", disabled=True)

    if analyzer and ProviderType.OPENROUTER in analyzer.get_available_providers():
        provider = analyzer.providers[ProviderType.OPENROUTER]
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"Default: `{provider.default_model}`")
        with col2:
            st.info(f"Fallback: `{provider.fallback_model}`")
        st.success(f"✅ {len(provider.api_keys)} key(s) loaded")
    else:
        st.warning("⚠️ No OpenRouter keys configured")

    if st.button("🔍 Test OpenRouter Connection", key="test_openrouter"):
        test_provider_connection(ProviderType.OPENROUTER)


def test_provider_connection(provider_type: ProviderType):
    """Test provider connection with a simple request."""
    analyzer = st.session_state.analyzer
    if not analyzer or provider_type not in analyzer.get_available_providers():
        st.error(f"{provider_type.value} not configured")
        return

    with st.spinner(f"Testing {provider_type.value}..."):
        try:
            provider = analyzer.providers[provider_type]
            # Create minimal test image
            test_img = Image.new("RGB", (100, 100), color="white")
            test_bytes = image_to_bytes(test_img)

            start = time.time()
            raw_response, fallback_used = provider.analyze(
                test_bytes,
                provider.default_model,
                "Return JSON: {\"test\": \"ok\"}"
            )
            latency = int((time.time() - start) * 1000)

            st.success(f"✅ Connected! Latency: {latency}ms, Fallback: {fallback_used}")
            st.json(raw_response)
        except Exception as e:
            st.error(f"❌ Failed: {e}")


def render_model_catalog(analyzer: Optional[VisionAnalyzer]):
    """Render filterable model catalog."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        provider_filter = st.selectbox(
            "Provider",
            options=["All"] + [p.value for p in ProviderType],
            index=0,
        )

    with col2:
        capability_filter = st.selectbox(
            "Capability",
            options=["All"] + [c.value for c in ModelCapability],
            index=0,
        )

    with col3:
        free_only = st.checkbox("Free only", value=False)

    with col4:
        vision_required = st.checkbox("Vision required", value=True)

    # Get filtered models
    provider_enum = ProviderType(provider_filter) if provider_filter != "All" else None
    capability_enum = ModelCapability(capability_filter) if capability_filter != "All" else None

    models = get_model_catalog(
        provider=provider_enum,
        capability=capability_enum,
        free_only=free_only,
        vision_required=vision_required,
    )

    # Display as table
    if models:
        df_data = []
        for m in models:
            caps = ", ".join([c.value for c in m.capabilities])
            df_data.append({
                "ID": m.id,
                "Provider": m.provider.value,
                "Name": m.display_name,
                "Capabilities": caps,
                "Free": "✅" if m.free else "💰",
                "Context": f"{m.context_window:,}",
                "Vision": "✅" if m.vision_capable else "❌",
                "Pricing": f"${m.input_price_per_m:.2f}/${m.output_price_per_m:.2f} per 1M" if m.input_price_per_m > 0 else "Free",
            })

        df = pd.DataFrame(df_data)

        # Style with safe mapping
        def style_free(val):
            return "color: #00FF7F;" if val == "✅" else "color: #FFB800;"

        def style_vision(val):
            return "color: #00FF7F;" if val == "✅" else "color: #FF4444;"

        styled = df.style.map(style_free, subset=["Free"]).map(style_vision, subset=["Vision"])
        st.dataframe(styled, use_container_width=True, hide_index=True)
    else:
        st.info("No models match the current filters")


# =====================================================================
# Tab 3: Signal History & Logs
# =====================================================================

def tab_signal_history():
    """Tab 3: Signal History & Logs."""
    st.markdown('<div class="card-title">📜 Signal History</div>', unsafe_allow_html=True)

    # Filters
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        symbol_filter = st.selectbox(
            "Symbol",
            options=["All"] + get_supported_symbols(),
            index=0,
        )
    with col2:
        action_filter = st.selectbox(
            "Action",
            options=["All", "buy", "sell", "wait"],
            index=0,
        )
    with col3:
        min_conf = st.slider("Min Confidence", 0.0, 1.0, 0.0, 0.05)
    with col4:
        limit = st.number_input("Limit", 10, 500, 100, 10)

    # Fetch logs
    logs = fetch_logs(
        limit=limit,
        symbol=symbol_filter if symbol_filter != "All" else None,
        action=action_filter if action_filter != "All" else None,
        min_confidence=min_conf,
    )

    if not logs:
        st.info("No analysis logs found. Run an analysis first.")
        return

    # Prepare dataframe
    rows = []
    for log in logs:
        trade = log.get("trade_setup", {})
        if not isinstance(trade, dict):
            continue
        rows.append({
            "Log ID": log.get("log_id", "")[:20],
            "Time": log.get("timestamp", "")[:19].replace("T", " "),
            "Symbol": log.get("symbol", ""),
            "TF": log.get("timeframe", ""),
            "Provider": log.get("provider", ""),
            "Model": log.get("model", "")[:30],
            "Action": trade.get("bias", ""),
            "Entry": f"{trade.get('entry_zone', [0,0])[0]:.5f}" if trade.get('entry_zone') else "—",
            "SL": f"{trade.get('stop_loss', 0):.5f}" if trade.get('stop_loss') else "—",
            "TP1": f"{trade.get('take_profits', [0])[0]:.5f}" if trade.get('take_profits') else "—",
            "R:R": f"{trade.get('risk_reward_ratio', 0):.2f}",
            "Conf": f"{trade.get('confidence', 0):.0%}",
            "Fallback": "✅" if log.get("fallback_used") else "❌",
        })

    df = pd.DataFrame(rows)

    # Style
    def style_action(val):
        colors = {"buy": "#00FF7F", "sell": "#FF4444", "wait": "#FFB800"}
        return f"color: {colors.get(val, '#8b949e')}; font-weight: 600;"

    styled = df.style.map(style_action, subset=["Action"])
    st.dataframe(styled, use_container_width=True, hide_index=True, height=400)

    # Action distribution chart
    if len(df) > 0:
        st.markdown('<div class="card-title">📊 Action Distribution</div>', unsafe_allow_html=True)
        action_counts = df["Action"].value_counts().reset_index()
        action_counts.columns = ["Action", "Count"]

        color_map = {"buy": "#00FF7F", "sell": "#FF4444", "wait": "#FFB800"}
        fig = px.pie(
            action_counts,
            values="Count",
            names="Action",
            color="Action",
            color_discrete_map=color_map,
            hole=0.4,
        )
        fig.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="#e6edf3",
            showlegend=True,
            margin=dict(t=0, b=0, l=0, r=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Detail view
    st.markdown('<div class="card-title">🔍 Log Detail</div>', unsafe_allow_html=True)
    log_options = [f"{r['Log ID']} | {r['Symbol']} {r['TF']} | {r['Action'].upper()} | {r['Conf']}" for _, r in df.iterrows()]
    selected_idx = st.selectbox("Select log", range(len(log_options)), format_func=lambda i: log_options[i])

    if selected_idx is not None and selected_idx < len(logs):
        log = logs[selected_idx]
        with st.expander("📄 Full JSON", expanded=False):
            st.json(log)


# =====================================================================
# Tab 4: JSON Exporter & MT5 Bridge
# =====================================================================

def tab_json_exporter():
    """Tab 4: JSON Exporter & MT5 Bridge."""
    st.markdown('<div class="card-title">📤 Export Signals for MT5 EA</div>', unsafe_allow_html=True)

    # Export filters
    col1, col2, col3 = st.columns(3)
    with col1:
        exp_symbol = st.selectbox("Symbol", ["All"] + get_supported_symbols(), key="exp_symbol")
    with col2:
        exp_action = st.selectbox("Action", ["All", "buy", "sell", "wait"], key="exp_action")
    with col3:
        exp_conf = st.slider("Min Confidence", 0.0, 1.0, 0.0, 0.05, key="exp_conf")

    col4, col5 = st.columns(2)
    with col4:
        exp_limit = st.number_input("Limit", 10, 1000, 100, 10, key="exp_limit")
    with col5:
        exp_format = st.selectbox("Format", ["JSON", "CSV"], key="exp_format")

    if st.button("📥 Generate Export", type="primary", use_container_width=True):
        logs = fetch_logs(
            limit=exp_limit,
            symbol=exp_symbol if exp_symbol != "All" else None,
            action=exp_action if exp_action != "All" else None,
            min_confidence=exp_conf,
        )

        if not logs:
            st.warning("No signals match the filters")
            return

        # Generate export
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        if exp_format == "JSON":
            export_data = {
                "exported_at": datetime.utcnow().isoformat() + "Z",
                "count": len(logs),
                "filters": {
                    "symbol": exp_symbol if exp_symbol != "All" else None,
                    "action": exp_action if exp_action != "All" else None,
                    "min_confidence": exp_conf,
                    "limit": exp_limit,
                },
                "signals": []
            }
            for log in logs:
                trade = log.get("trade_setup", {})
                if not isinstance(trade, dict):
                    continue
                export_data["signals"].append({
                    "log_id": log.get("log_id"),
                    "symbol": log.get("symbol"),
                    "timeframe": log.get("timeframe"),
                    "provider": log.get("provider"),
                    "model": log.get("model"),
                    "timestamp": log.get("timestamp"),
                    "action": trade.get("bias"),
                    "entry_zone": trade.get("entry_zone"),
                    "stop_loss": trade.get("stop_loss"),
                    "take_profits": trade.get("take_profits"),
                    "risk_reward": trade.get("risk_reward_ratio"),
                    "confidence": trade.get("confidence"),
                    "rationale": trade.get("rationale"),
                })

            json_str = json.dumps(export_data, indent=2, default=str)
            st.download_button(
                "💾 Download JSON",
                data=json_str,
                file_name=f"signals_{timestamp}.json",
                mime="application/json",
                use_container_width=True,
            )

            # Preview
            with st.expander("📄 Preview JSON", expanded=True):
                st.code(json_str[:5000] + ("..." if len(json_str) > 5000 else ""), language="json")

        else:
            # CSV
            import csv
            output = io.StringIO()
            fieldnames = [
                "log_id", "symbol", "timeframe", "provider", "model", "timestamp",
                "action", "entry_low", "entry_high", "stop_loss",
                "tp1", "tp2", "tp3", "risk_reward", "confidence", "rationale"
            ]
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()

            for log in logs:
                trade = log.get("trade_setup", {})
                if not isinstance(trade, dict):
                    continue
                entry = trade.get("entry_zone", [0, 0])
                tps = trade.get("take_profits", [])
                writer.writerow({
                    "log_id": log.get("log_id"),
                    "symbol": log.get("symbol"),
                    "timeframe": log.get("timeframe"),
                    "provider": log.get("provider"),
                    "model": log.get("model"),
                    "timestamp": log.get("timestamp"),
                    "action": trade.get("bias"),
                    "entry_low": entry[0] if len(entry) > 0 else 0,
                    "entry_high": entry[1] if len(entry) > 1 else 0,
                    "stop_loss": trade.get("stop_loss", 0),
                    "tp1": tps[0] if len(tps) > 0 else 0,
                    "tp2": tps[1] if len(tps) > 1 else 0,
                    "tp3": tps[2] if len(tps) > 2 else 0,
                    "risk_reward": trade.get("risk_reward_ratio", 0),
                    "confidence": trade.get("confidence", 0),
                    "rationale": trade.get("rationale", ""),
                })

            csv_str = output.getvalue()
            st.download_button(
                "💾 Download CSV",
                data=csv_str,
                file_name=f"signals_{timestamp}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            with st.expander("📄 Preview CSV", expanded=True):
                st.code(csv_str[:3000] + ("..." if len(csv_str) > 3000 else ""))

        st.success(f"✅ Export ready: {len([l for l in logs if isinstance(l.get('trade_setup'), dict)])} signals")

    st.divider()

    # MT5 Bridge Documentation
    st.markdown('<div class="card-title">🔌 MT5 Bridge Integration</div>', unsafe_allow_html=True)

    st.markdown("""
    ### HTTP Endpoint (Recommended)
    ```
    GET http://localhost:8000/export/json?limit=50&symbol=XAUUSD&action=buy&min_confidence=0.6
    ```
    Returns standardized JSON array of signals for EA consumption.

    ### MQL5 Integration Example
    ```cpp
    // Wiki_24K_FX_AI Signal Consumer
    #include <Json.mqh>

    struct Signal {
        string symbol;
        string timeframe;
        ENUM_ORDER_TYPE action;  // ORDER_TYPE_BUY / ORDER_TYPE_SELL
        double entry_low;
        double entry_high;
        double stop_loss;
        double tp1, tp2, tp3;
        double risk_reward;
        double confidence;
        datetime timestamp;
    };

    void FetchSignals() {
        string url = "http://localhost:8000/export/json?limit=20";
        string response;
        if (WebRequest("GET", url, NULL, 0, NULL, 0, response) == 0) {
            CJsonParser parser;
            if (parser.Parse(response)) {
                // Parse signals array...
            }
        }
    }
    ```

    ### JSON Signal Schema
    ```json
    {
      "log_id": "2024-01-15T10-30-00_abc12345",
      "symbol": "XAUUSD",
      "timeframe": "H4",
      "provider": "google",
      "model": "gemini-2.5-flash",
      "timestamp": "2024-01-15T10:30:00Z",
      "action": "buy",
      "entry_zone": [2350.25, 2351.00],
      "stop_loss": 2345.00,
      "take_profits": [2360.00, 2370.50, 2385.00],
      "risk_reward": 3.2,
      "confidence": 0.82,
      "rationale": "Bullish structure on H4 with BOS at 2348..."
    }
    ```

    ### File-based Export (Alternative)
    - JSON: `./exports/signals_YYYYMMDD_HHMMSS.json`
    - CSV: `./exports/signals_YYYYMMDD_HHMMSS.csv`
    - Configure `EXPORT_JSON_PATH` and `EXPORT_CSV_PATH` in `.env`
    """)


# =====================================================================
# Main App
# =====================================================================

def main():
    """Main Streamlit application."""
    init_session_state()

    # Initialize analyzer on first load
    if st.session_state.analyzer is None:
        with st.spinner("Initializing AI providers..."):
            get_analyzer()

    # Top bar
    render_top_bar()

    # Tabs
    tabs = st.tabs([
        "📈 Live Analyzer",
        "⚙️ Model & API Settings",
        "📜 Signal History",
        "📤 JSON Exporter & MT5",
    ])

    with tabs[0]:
        tab_live_analyzer()

    with tabs[1]:
        tab_model_settings()

    with tabs[2]:
        tab_signal_history()

    with tabs[3]:
        tab_json_exporter()

    # Footer
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: var(--text-muted); font-size: 0.8rem;">
        Wiki_24K_FX_AI • Multi-provider AI Chart Analysis • Not financial advice
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()