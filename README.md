# Wiki_24K_FX_AI

**Multi-provider AI Chart Analysis for Trading**

A production-ready Python trading chart analysis web application with Streamlit UI, FastAPI backend, and support for multiple AI providers (Google Gemini, OpenAI, OpenRouter).

## Features

- **Multi-Timeframe Analysis**: D1, H4, H1, M30, M15, M5, M1
- **Supported Instruments**: XAUUSD, XAGUSD, EURUSD, GBPUSD, USDJPY, USDCAD, BTCUSD (with broker variant normalization)
- **AI Providers**:
  - Google Gemini (google-genai SDK) with 3-key rotation & fallback
  - OpenAI (GPT-4o, GPT-4o-mini, o1, o3-mini) with custom base URL support
  - OpenRouter (30+ models across Google, Anthropic, Meta, Qwen, DeepSeek) with multi-key rotation
- **Structured JSON Output**: Bias, entry zone, stop loss, take profits (1:2, 1:3, 1:4+), risk:reward, confidence, rationale
- **Streamlit UI**: Dark theme, mobile-responsive, camera capture, scan animation, 4-tab layout
- **FastAPI Backend**: REST endpoints for analysis, model catalog, signal export, MT5 bridge
- **MT5 Bridge**: JSON/CSV export for EA automation

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Copy `.env.example` to `.env` and add your API keys:

```bash
cp .env.example .env
# Edit .env with your keys
```

Required keys (at least one provider):
- **Google**: Get from [Google AI Studio](https://aistudio.google.com/apikey)
- **OpenAI**: Get from [OpenAI Platform](https://platform.openai.com/api-keys)
- **OpenRouter**: Get from [OpenRouter](https://openrouter.ai/keys)

### 3. Run Application

```bash
python main.py
```

This starts:
- FastAPI at `http://localhost:8000` (API docs at `/docs`)
- Streamlit at `http://localhost:8501`

Press `Ctrl+C` to stop both cleanly.

## Project Structure

```
wiki_24k_fx_ai/
├── main.py                 # Entry point (launches FastAPI + Streamlit)
├── app_ui.py               # Streamlit UI (4 tabs)
├── vision_analyzer.py      # Multi-provider vision analysis
├── fast_api_server.py      # FastAPI REST endpoints
├── symbol_normalizer.py    # Broker symbol normalization
├── .env                    # Configuration (API keys, settings)
├── .env.example            # Template
├── requirements.txt        # Dependencies
├── analysis_logs/          # Auto-generated analysis logs
└── exports/                # Auto-generated JSON/CSV exports
```

## Usage

### Streamlit UI (4 Tabs)

1. **📈 Live Analyzer**: Upload chart or use camera, select symbol/timeframe/provider/model, get instant analysis
2. **⚙️ Model & API Settings**: Configure API keys, test connections, browse model catalog (filter by provider/capability/free)
3. **📜 Signal History**: View past analyses with filters, Plotly action distribution chart, detail view
4. **📤 JSON Exporter & MT5 Bridge**: Export filtered signals as JSON/CSV, MQL5 integration docs

### FastAPI Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check, provider status |
| `/analyze-chart` | POST | Analyze chart image (multipart) |
| `/ticker/{symbol}` | GET | Simulated ticker data |
| `/tickers` | GET | All tickers |
| `/models` | GET | Model catalog (filterable) |
| `/models/{id}` | GET | Model details |
| `/test-model` | POST | Test model with prompt |
| `/update-keys` | POST | Update API keys at runtime |
| `/logs` | GET | Analysis logs (filterable) |
| `/logs/{id}` | GET/DELETE | Log detail/delete |
| `/export` | POST | Export signals (JSON/CSV) |
| `/export/json` | GET | JSON export for MT5 EA |
| `/symbols` | GET | Supported symbols & variants |

### Example API Calls

```bash
# Health check
curl http://localhost:8000/health

# Analyze chart
curl -X POST http://localhost:8000/analyze-chart \
  -F "file=@chart.png" \
  -F "symbol=XAUUSD" \
  -F "timeframe=H4" \
  -F "provider=google" \
  -F "model=gemini-2.5-flash"

# Export signals for MT5
curl "http://localhost:8000/export/json?limit=20&symbol=XAUUSD&action=buy&min_confidence=0.7"

# List models
curl "http://localhost:8000/models?provider=google&free_only=true"
```

## Symbol Normalization

Broker variants are automatically normalized to canonical symbols:

| Input | Normalized |
|-------|------------|
| `XAUUSD.x`, `XAUUSD.m`, `GOLD`, `XAU/USD` | `XAUUSD` |
| `XAGUSD.x`, `SILVER`, `XAG/USD` | `XAGUSD` |
| `EUR/USD`, `EUR.USD`, `EUR_USD` | `EURUSD` |
| `GBP/USD`, `BTC/USD`, `BITCOIN` | `GBPUSD`, `BTCUSD` |

## Model Catalog

### Google Gemini
- `gemini-2.5-pro` - Most capable, 2M context
- `gemini-2.5-flash` - Fast, efficient, 1M context
- `gemini-1.5-pro` - Previous gen Pro
- `gemini-1.5-flash` - Free tier
- `gemini-flash-latest` - Auto-updated
- `gemma-3-27b-it` - Open weights with vision

### OpenAI
- `gpt-4o` - Flagship multimodal
- `gpt-4o-mini` - Cost-efficient
- `gpt-4-turbo` - Previous flagship
- `o1`, `o1-mini`, `o3-mini` - Reasoning (no vision)

### OpenRouter (30+ models)
- Google: `google/gemini-2.5-pro`, `google/gemini-2.5-flash`, `google/gemma-3-27b-it:free`
- Anthropic: `anthropic/claude-3.5-sonnet`, `anthropic/claude-3.5-haiku`
- Meta: `meta-llama/llama-3.2-90b-vision`, `meta-llama/llama-3.2-11b-vision`
- Qwen: `qwen/qwen-2.5-vl-72b`
- DeepSeek: `deepseek/deepseek-chat` (reasoning, no vision)
- Many more with `:free` variants

## MT5 Bridge Integration

### HTTP Endpoint (Recommended)
```mql5
// Fetch signals from Wiki_24K_FX_AI
string url = "http://localhost:8000/export/json?limit=20&symbol=XAUUSD";
string response;
if (WebRequest("GET", url, NULL, 0, NULL, 0, response) == 0) {
    // Parse JSON and execute trades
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

### File-based Export
- JSON: `./exports/signals_YYYYMMDD_HHMMSS.json`
- CSV: `./exports/signals_YYYYMMDD_HHMMSS.csv`
- Configure paths in `.env`: `EXPORT_JSON_PATH`, `EXPORT_CSV_PATH`

## Configuration

Key environment variables in `.env`:

```env
# Provider selection
DEFAULT_PROVIDER=google

# Google (up to 3 keys for rotation)
GOOGLE_API_KEY_1=your_key
GOOGLE_API_KEY_2=backup_key
GOOGLE_API_KEY_3=backup_key2
GOOGLE_DEFAULT_MODEL=gemini-2.5-flash
GOOGLE_FALLBACK_MODEL=gemini-1.5-flash

# OpenAI
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=https://api.openai.com/v1  # Optional
OPENAI_DEFAULT_MODEL=gpt-4o
OPENAI_FALLBACK_MODEL=gpt-4o-mini

# OpenRouter
OPENROUTER_API_KEY=your_key
OPENROUTER_API_KEYS=key2,key3  # Comma-separated extras
OPENROUTER_DEFAULT_MODEL=google/gemini-2.5-flash
OPENROUTER_FALLBACK_MODEL=google/gemini-1.5-flash

# Ports
STREAMLIT_PORT=8501
FASTAPI_PORT=8000
```

## Architecture

```
┌─────────────────┐     ┌──────────────────┐
│   Streamlit     │────▶│    FastAPI       │
│   (Port 8501)   │     │   (Port 8000)    │
└─────────────────┘     └────────┬─────────┘
                                 │
                    ┌────────────┼────────────┐
                    ▼            ▼            ▼
              ┌─────────┐  ┌──────────┐  ┌────────────┐
              │ Google  │  │  OpenAI  │  │ OpenRouter │
              │ Provider│  │ Provider │  │ Provider   │
              └────┬────┘  └────┬─────┘  └─────┬──────┘
                   │            │              │
                   ▼            ▼              ▼
              ┌──────────────────────────────────────┐
              │        Vision Analyzer               │
              │  - Key rotation                      │
              │  - Model fallback                    │
              │  - Structured JSON output            │
              │  - Symbol normalization              │
              └──────────────────────────────────────┘
```

## Error Handling

The application follows strict engineering rules:

1. **Safe Null Guards**: All dict access uses `isinstance(obj, dict)` and `.get()` defaults
2. **Modern Pandas**: Uses `.map()` not deprecated `.applymap()`
3. **Clean Startup**: `check_dependencies()` handles list/dict safely
4. **Structured Output**: Validated Pydantic models, clear error banners
5. **No Mocks**: Raises `RuntimeError` on missing keys/invalid responses

## Development

### Run Tests
```bash
pytest -v
```

### Code Quality
```bash
# Type checking
mypy vision_analyzer.py fast_api_server.py app_ui.py

# Linting
ruff check .
```

### Build Executable (Windows)
```bash
python build_exe.py --all
```

## Requirements

- Python 3.11+
- At least one AI provider API key
- 4GB+ RAM recommended
- Windows/Linux/macOS

## License

MIT License - See LICENSE file for details.

## Disclaimer

**This software is for educational and research purposes only. Not financial advice. Trading involves substantial risk of loss. Always verify signals with your own analysis and apply proper risk management.**