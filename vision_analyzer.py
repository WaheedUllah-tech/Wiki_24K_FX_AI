"""
Vision Analyzer for Wiki_24K_FX_AI.

Multi-provider chart analysis using Google Gemini (google-genai SDK),
OpenAI, and OpenRouter with automatic fallback, key rotation,
and structured JSON output.
"""

from __future__ import annotations

import base64
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

from loguru import logger
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

# Provider SDKs
try:
    from google import genai
    from google.genai import types as google_types
    GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    GOOGLE_GENAI_AVAILABLE = False
    logger.warning("google-genai not installed. Google provider unavailable.")

try:
    from openai import OpenAI, AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("openai not installed. OpenAI provider unavailable.")

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    logger.warning("httpx not installed. OpenRouter provider unavailable.")


# =====================================================================
# Enums & Constants
# =====================================================================

class ProviderType(str, Enum):
    GOOGLE = "google"
    OPENAI = "openai"
    OPENROUTER = "openrouter"


class ModelCapability(str, Enum):
    VISION = "vision"
    REASONING = "reasoning"
    FAST = "fast"
    PREMIUM = "premium"
    CODING = "coding"


class TradeAction(str, Enum):
    BUY = "buy"
    SELL = "sell"
    WAIT = "wait"


class TrendDirection(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    RANGING = "ranging"
    UNKNOWN = "unknown"


# =====================================================================
# Pydantic Models for Structured Output
# =====================================================================

class KeyLevel(BaseModel):
    price: float
    type: str  # "support", "resistance", "order_block", "fvg", "liquidity"
    strength: Optional[str] = None  # "strong", "medium", "weak"
    timeframe: Optional[str] = None


class TradeSetup(BaseModel):
    bias: TradeAction
    entry_zone: Tuple[float, float] = Field(..., min_length=2, max_length=2)
    stop_loss: float
    take_profits: List[float] = Field(..., min_length=1)
    risk_reward_ratio: float
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str
    timeframe: str
    symbol: str


class MarketStructure(BaseModel):
    trend: TrendDirection
    higher_highs: bool = False
    higher_lows: bool = False
    lower_highs: bool = False
    lower_lows: bool = False
    bos_detected: bool = False  # Break of Structure
    choch_detected: bool = False  # Change of Character
    key_levels: List[KeyLevel] = Field(default_factory=list)


class ChartAnalysis(BaseModel):
    symbol: str
    timeframe: str
    provider: ProviderType
    model: str
    timestamp: str
    market_structure: MarketStructure
    trade_setup: TradeSetup
    raw_response: Dict[str, Any] = Field(default_factory=dict)
    fallback_used: bool = False
    processing_time_ms: int = 0


# =====================================================================
# Model Catalog
# =====================================================================

@dataclass
class ModelInfo:
    id: str
    provider: ProviderType
    display_name: str
    capabilities: List[ModelCapability]
    free: bool = False
    context_window: int = 128000
    input_price_per_m: float = 0.0  # USD per million tokens
    output_price_per_m: float = 0.0
    description: str = ""
    vision_capable: bool = True


# Curated model catalog
MODEL_CATALOG: Dict[str, ModelInfo] = {
    # Google Gemini Models
    "gemini-2.5-pro": ModelInfo(
        id="gemini-2.5-pro",
        provider=ProviderType.GOOGLE,
        display_name="Gemini 2.5 Pro",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=2000000,
        input_price_per_m=1.25,
        output_price_per_m=5.00,
        description="Most capable Gemini model with advanced reasoning",
    ),
    "gemini-2.5-flash": ModelInfo(
        id="gemini-2.5-flash",
        provider=ProviderType.GOOGLE,
        display_name="Gemini 2.5 Flash",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST, ModelCapability.REASONING],
        free=False,
        context_window=1000000,
        input_price_per_m=0.075,
        output_price_per_m=0.30,
        description="Fast, efficient model with strong reasoning",
    ),
    "gemini-2.0-flash": ModelInfo(
        id="gemini-2.0-flash",
        provider=ProviderType.GOOGLE,
        display_name="Gemini 2.0 Flash",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST],
        free=False,
        context_window=1000000,
        input_price_per_m=0.10,
        output_price_per_m=0.40,
        description="Fast multimodal model",
    ),
    "gemini-1.5-pro": ModelInfo(
        id="gemini-1.5-pro",
        provider=ProviderType.GOOGLE,
        display_name="Gemini 1.5 Pro",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=2000000,
        input_price_per_m=3.50,
        output_price_per_m=10.50,
        description="Previous generation Pro model",
    ),
    "gemini-1.5-flash": ModelInfo(
        id="gemini-1.5-flash",
        provider=ProviderType.GOOGLE,
        display_name="Gemini 1.5 Flash",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST],
        free=True,
        context_window=1000000,
        input_price_per_m=0.075,
        output_price_per_m=0.30,
        description="Free tier efficient model",
    ),
    "gemini-flash-latest": ModelInfo(
        id="gemini-flash-latest",
        provider=ProviderType.GOOGLE,
        display_name="Gemini Flash Latest",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST],
        free=True,
        context_window=1000000,
        description="Auto-updated latest Flash model",
    ),
    # Gemma models (if vision-capable on endpoint)
    "gemma-3-27b-it": ModelInfo(
        id="gemma-3-27b-it",
        provider=ProviderType.GOOGLE,
        display_name="Gemma 3 27B IT",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING],
        free=True,
        context_window=128000,
        description="Open weights model with vision",
    ),

    # OpenAI Models
    "gpt-4o": ModelInfo(
        id="gpt-4o",
        provider=ProviderType.OPENAI,
        display_name="GPT-4o",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=128000,
        input_price_per_m=2.50,
        output_price_per_m=10.00,
        description="Flagship multimodal model",
    ),
    "gpt-4o-mini": ModelInfo(
        id="gpt-4o-mini",
        provider=ProviderType.OPENAI,
        display_name="GPT-4o Mini",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST],
        free=False,
        context_window=128000,
        input_price_per_m=0.15,
        output_price_per_m=0.60,
        description="Cost-efficient multimodal model",
    ),
    "gpt-4-turbo": ModelInfo(
        id="gpt-4-turbo",
        provider=ProviderType.OPENAI,
        display_name="GPT-4 Turbo",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=128000,
        input_price_per_m=10.00,
        output_price_per_m=30.00,
        description="Previous flagship with vision",
    ),
    "o1": ModelInfo(
        id="o1",
        provider=ProviderType.OPENAI,
        display_name="o1",
        capabilities=[ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=200000,
        input_price_per_m=15.00,
        output_price_per_m=60.00,
        vision_capable=False,
        description="Advanced reasoning model (no vision)",
    ),
    "o1-mini": ModelInfo(
        id="o1-mini",
        provider=ProviderType.OPENAI,
        display_name="o1-mini",
        capabilities=[ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=128000,
        input_price_per_m=3.00,
        output_price_per_m=12.00,
        vision_capable=False,
        description="Cost-efficient reasoning model (no vision)",
    ),
    "o3-mini": ModelInfo(
        id="o3-mini",
        provider=ProviderType.OPENAI,
        display_name="o3-mini",
        capabilities=[ModelCapability.REASONING, ModelCapability.CODING, ModelCapability.FAST],
        free=False,
        context_window=200000,
        input_price_per_m=1.10,
        output_price_per_m=4.40,
        vision_capable=False,
        description="Latest reasoning model (no vision)",
    ),

    # OpenRouter Models (selected popular ones)
    "google/gemini-2.5-pro": ModelInfo(
        id="google/gemini-2.5-pro",
        provider=ProviderType.OPENROUTER,
        display_name="Gemini 2.5 Pro (OpenRouter)",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=2000000,
        description="Via OpenRouter",
    ),
    "google/gemini-2.5-flash": ModelInfo(
        id="google/gemini-2.5-flash",
        provider=ProviderType.OPENROUTER,
        display_name="Gemini 2.5 Flash (OpenRouter)",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST, ModelCapability.REASONING],
        free=False,
        context_window=1000000,
        description="Via OpenRouter",
    ),
    "google/gemini-flash-1.5": ModelInfo(
        id="google/gemini-flash-1.5",
        provider=ProviderType.OPENROUTER,
        display_name="Gemini 1.5 Flash (OpenRouter)",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST],
        free=True,
        context_window=1000000,
        description="Free tier via OpenRouter",
    ),
    "google/gemma-3-27b-it:free": ModelInfo(
        id="google/gemma-3-27b-it:free",
        provider=ProviderType.OPENROUTER,
        display_name="Gemma 3 27B IT (Free)",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING],
        free=True,
        context_window=128000,
        description="Free open weights model",
    ),
    "openai/gpt-4o": ModelInfo(
        id="openai/gpt-4o",
        provider=ProviderType.OPENROUTER,
        display_name="GPT-4o (OpenRouter)",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=128000,
        description="Via OpenRouter",
    ),
    "openai/gpt-4o-mini": ModelInfo(
        id="openai/gpt-4o-mini",
        provider=ProviderType.OPENROUTER,
        display_name="GPT-4o Mini (OpenRouter)",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST],
        free=False,
        context_window=128000,
        description="Via OpenRouter",
    ),
    "anthropic/claude-3.5-sonnet": ModelInfo(
        id="anthropic/claude-3.5-sonnet",
        provider=ProviderType.OPENROUTER,
        display_name="Claude 3.5 Sonnet",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=200000,
        description="Anthropic's flagship via OpenRouter",
    ),
    "anthropic/claude-3.5-haiku": ModelInfo(
        id="anthropic/claude-3.5-haiku",
        provider=ProviderType.OPENROUTER,
        display_name="Claude 3.5 Haiku",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST],
        free=False,
        context_window=200000,
        description="Fast Anthropic model via OpenRouter",
    ),
    "meta-llama/llama-3.2-90b-vision": ModelInfo(
        id="meta-llama/llama-3.2-90b-vision",
        provider=ProviderType.OPENROUTER,
        display_name="Llama 3.2 90B Vision",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING],
        free=False,
        context_window=131072,
        description="Meta's vision model via OpenRouter",
    ),
    "meta-llama/llama-3.2-11b-vision": ModelInfo(
        id="meta-llama/llama-3.2-11b-vision",
        provider=ProviderType.OPENROUTER,
        display_name="Llama 3.2 11B Vision",
        capabilities=[ModelCapability.VISION, ModelCapability.FAST],
        free=False,
        context_window=131072,
        description="Smaller Llama vision model via OpenRouter",
    ),
    "qwen/qwen-2.5-vl-72b": ModelInfo(
        id="qwen/qwen-2.5-vl-72b",
        provider=ProviderType.OPENROUTER,
        display_name="Qwen 2.5 VL 72B",
        capabilities=[ModelCapability.VISION, ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=131072,
        description="Alibaba's vision model via OpenRouter",
    ),
    "deepseek/deepseek-chat": ModelInfo(
        id="deepseek/deepseek-chat",
        provider=ProviderType.OPENROUTER,
        display_name="DeepSeek Chat",
        capabilities=[ModelCapability.REASONING, ModelCapability.CODING],
        free=False,
        context_window=128000,
        vision_capable=False,
        description="DeepSeek reasoning model (no vision)",
    ),
}


def get_model_catalog(provider: Optional[ProviderType] = None,
                      capability: Optional[ModelCapability] = None,
                      free_only: bool = False,
                      vision_required: bool = True) -> List[ModelInfo]:
    """Filter model catalog by criteria."""
    results = []
    for model in MODEL_CATALOG.values():
        if provider and model.provider != provider:
            continue
        if capability and capability not in model.capabilities:
            continue
        if free_only and not model.free:
            continue
        if vision_required and not model.vision_capable:
            continue
        results.append(model)
    return sorted(results, key=lambda m: (not m.free, m.display_name))


def get_model_info(model_id: str) -> Optional[ModelInfo]:
    """Get model info by ID."""
    return MODEL_CATALOG.get(model_id)


# =====================================================================
# Analysis Prompt
# =====================================================================

VISION_PROMPT = """You are an expert technical analyst specializing in multi-timeframe chart analysis for forex, metals, and crypto markets.

Analyze the provided chart image and return a COMPLETE, VALID JSON object with the following exact structure. No markdown, no extra commentary, just the JSON.

{
  "symbol": "string (e.g., XAUUSD, EURUSD, BTCUSD)",
  "timeframe": "string (D1, H4, M15, M1)",
  "market_structure": {
    "trend": "bullish|bearish|ranging|unknown",
    "higher_highs": boolean,
    "higher_lows": boolean,
    "lower_highs": boolean,
    "lower_lows": boolean,
    "bos_detected": boolean,
    "choch_detected": boolean,
    "key_levels": [
      {
        "price": number,
        "type": "support|resistance|order_block|fvg|liquidity",
        "strength": "strong|medium|weak",
        "timeframe": "string"
      }
    ]
  },
  "trade_setup": {
    "bias": "buy|sell|wait",
    "entry_zone": [number, number],
    "stop_loss": number,
    "take_profits": [number, number, number],
    "risk_reward_ratio": number,
    "confidence": number (0.0 to 1.0),
    "rationale": "string (detailed reasoning for the setup)",
    "timeframe": "string",
    "symbol": "string"
  }
}

CRITICAL RULES:
1. Detect the EXACT symbol and timeframe from the chart (look at top-left/right of chart).
2. Identify market structure: HH/HL/LH/LL, BOS, CHoCH.
3. Mark key levels: Support/Resistance, Order Blocks, Fair Value Gaps (FVG), Liquidity pools/sweeps.
4. Fibonacci retracements/extensions if visible.
5. Entry zone must be a tight range [low, high] near a key level.
6. Stop loss must be beyond the invalidation level (swing point or structure break).
7. Take profits: minimum 3 levels targeting 1:2, 1:3, 1:4+ risk:reward.
8. Risk:reward ratio must be >= 2.0 for buy/sell bias.
9. Confidence: 0.0-1.0 based on confluence of factors.
10. If unclear/no setup: bias="wait", entry_zone=[0,0], stop_loss=0, take_profits=[], risk_reward_ratio=0, confidence=0, rationale="No clear setup detected".
11. Return ONLY valid JSON. No markdown fences. No extra keys.
"""


# =====================================================================
# Base Provider Abstract Class
# =====================================================================

class BaseProvider(ABC):
    """Abstract base class for AI providers."""

    def __init__(self, api_keys: List[str], default_model: str, fallback_model: str):
        self.api_keys = [k for k in api_keys if k and k.strip()]
        self.default_model = default_model
        self.fallback_model = fallback_model
        self._current_key_index = 0
        self._client = None

    @abstractmethod
    def _create_client(self, api_key: str) -> Any:
        """Create provider-specific client."""
        pass

    @abstractmethod
    def _analyze_with_client(self, client: Any, model: str, image_bytes: bytes,
                              prompt: str) -> Dict[str, Any]:
        """Analyze image with provider client."""
        pass

    @abstractmethod
    def _is_rate_limit_error(self, error: Exception) -> bool:
        """Check if error is rate limit / quota."""
        pass

    @abstractmethod
    def _is_auth_error(self, error: Exception) -> bool:
        """Check if error is authentication / invalid key."""
        pass

    @abstractmethod
    def _is_model_not_found(self, error: Exception) -> bool:
        """Check if error is model not found / 404."""
        pass

    def _rotate_key(self) -> bool:
        """Rotate to next API key. Returns True if rotated, False if exhausted."""
        if len(self.api_keys) <= 1:
            return False
        self._current_key_index = (self._current_key_index + 1) % len(self.api_keys)
        self._client = None  # Force client recreation
        logger.info(f"Rotated to API key index {self._current_key_index}")
        return True

    def _get_client(self) -> Any:
        """Get or create client with current key."""
        if self._client is None and self.api_keys:
            self._client = self._create_client(self.api_keys[self._current_key_index])
        return self._client

    def analyze(self, image_bytes: bytes, model: Optional[str] = None,
                prompt: Optional[str] = None) -> Tuple[Dict[str, Any], bool]:
        """
        Analyze chart image with fallback and key rotation.

        Returns:
            Tuple of (response_dict, fallback_used)
        """
        model = model or self.default_model
        prompt = prompt or VISION_PROMPT
        fallback_used = False

        # Try primary model
        for attempt in range(len(self.api_keys) * 2):  # Max attempts across keys
            client = self._get_client()
            if not client:
                raise RuntimeError(f"No valid API keys configured for {self.__class__.__name__}")

            try:
                response = self._analyze_with_client(client, model, image_bytes, prompt)
                return response, fallback_used

            except Exception as e:
                logger.warning(f"{self.__class__.__name__} error (key {self._current_key_index}, model {model}): {e}")

                # Determine error type
                if self._is_auth_error(e) or self._is_rate_limit_error(e):
                    if not self._rotate_key():
                        break  # Exhausted all keys
                    continue  # Retry with new key

                if self._is_model_not_found(e):
                    # Model not available, try fallback
                    if model != self.fallback_model and not fallback_used:
                        logger.info(f"Model {model} not found, falling back to {self.fallback_model}")
                        model = self.fallback_model
                        fallback_used = True
                        continue
                    break

                # Other errors - don't retry
                raise

        # All keys exhausted or fallback failed
        raise RuntimeError(f"All API keys exhausted or models unavailable for {self.__class__.__name__}")


# =====================================================================
# Google Provider (google-genai SDK)
# =====================================================================

class GoogleProvider(BaseProvider):
    """Google Gemini provider using google-genai SDK."""

    def __init__(self, api_keys: List[str], default_model: str = "gemini-2.5-flash",
                 fallback_model: str = "gemini-1.5-flash"):
        if not GOOGLE_GENAI_AVAILABLE:
            raise RuntimeError("google-genai package not installed. Run: pip install google-genai")
        super().__init__(api_keys, default_model, fallback_model)

    def _create_client(self, api_key: str) -> Any:
        return genai.Client(api_key=api_key)

    def _analyze_with_client(self, client: Any, model: str, image_bytes: bytes,
                              prompt: str) -> Dict[str, Any]:
        # Prepare image
        image_part = google_types.Part.from_bytes(data=image_bytes, mime_type="image/png")

        # Generate content with JSON response
        response = client.models.generate_content(
            model=model,
            contents=[prompt, image_part],
            config=google_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=4096,
            )
        )

        # Parse JSON response
        text = response.text or ""
        text = text.strip()

        # Strip markdown fences if present
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        return json.loads(text)

    def _is_rate_limit_error(self, error: Exception) -> bool:
        error_str = str(error).lower()
        return any(x in error_str for x in ["429", "quota", "rate limit", "resource exhausted"])

    def _is_auth_error(self, error: Exception) -> bool:
        error_str = str(error).lower()
        return any(x in error_str for x in ["401", "403", "unauthorized", "forbidden", "invalid api key"])

    def _is_model_not_found(self, error: Exception) -> bool:
        error_str = str(error).lower()
        return any(x in error_str for x in ["404", "not found", "model not found"])


# =====================================================================
# OpenAI Provider
# =====================================================================

class OpenAIProvider(BaseProvider):
    """OpenAI provider (supports custom base URL)."""

    def __init__(self, api_keys: List[str], default_model: str = "gpt-4o",
                 fallback_model: str = "gpt-4o-mini", base_url: Optional[str] = None):
        if not OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed. Run: pip install openai")
        self.base_url = base_url
        super().__init__(api_keys, default_model, fallback_model)

    def _create_client(self, api_key: str) -> Any:
        return OpenAI(api_key=api_key, base_url=self.base_url)

    def _analyze_with_client(self, client: Any, model: str, image_bytes: bytes,
                              prompt: str) -> Dict[str, Any]:
        # Encode image to base64
        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_image}", "detail": "high"}
                        }
                    ]
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=4096,
        )

        content = response.choices[0].message.content or "{}"
        return json.loads(content)

    def _is_rate_limit_error(self, error: Exception) -> bool:
        error_str = str(error).lower()
        return any(x in error_str for x in ["429", "rate limit", "quota"])

    def _is_auth_error(self, error: Exception) -> bool:
        error_str = str(error).lower()
        return any(x in error_str for x in ["401", "403", "unauthorized", "invalid api key"])

    def _is_model_not_found(self, error: Exception) -> bool:
        error_str = str(error).lower()
        return any(x in error_str for x in ["404", "model not found", "does not exist"])


# =====================================================================
# OpenRouter Provider
# =====================================================================

class OpenRouterProvider(BaseProvider):
    """OpenRouter provider with multi-key support."""

    def __init__(self, api_keys: List[str], default_model: str = "google/gemini-2.5-flash",
                 fallback_model: str = "google/gemini-1.5-flash"):
        if not HTTPX_AVAILABLE:
            raise RuntimeError("httpx package not installed. Run: pip install httpx")
        super().__init__(api_keys, default_model, fallback_model)
        self.base_url = "https://openrouter.ai/api/v1"

    def _create_client(self, api_key: str) -> Any:
        return httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/wiki-24k-fx-ai",
                "X-Title": "Wiki_24K_FX_AI",
            },
            timeout=120.0,
        )

    def _analyze_with_client(self, client: Any, model: str, image_bytes: bytes,
                              prompt: str) -> Dict[str, Any]:
        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_image}", "detail": "high"}
                        }
                    ]
                }
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
            "max_tokens": 4096,
        }

        response = client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()

        content = data["choices"][0]["message"]["content"] or "{}"
        return json.loads(content)

    def _is_rate_limit_error(self, error: Exception) -> bool:
        if isinstance(error, httpx.HTTPStatusError):
            return error.response.status_code == 429
        error_str = str(error).lower()
        return "rate limit" in error_str or "429" in error_str

    def _is_auth_error(self, error: Exception) -> bool:
        if isinstance(error, httpx.HTTPStatusError):
            return error.response.status_code in (401, 403)
        error_str = str(error).lower()
        return any(x in error_str for x in ["401", "403", "unauthorized", "invalid key"])

    def _is_model_not_found(self, error: Exception) -> bool:
        if isinstance(error, httpx.HTTPStatusError):
            return error.response.status_code == 404
        error_str = str(error).lower()
        return "404" in error_str or "not found" in error_str

    def close(self):
        """Close HTTP client."""
        if self._client:
            self._client.close()
            self._client = None


# =====================================================================
# Vision Analyzer Main Class
# =====================================================================

class VisionAnalyzer:
    """
    Main analyzer coordinating multi-provider chart analysis.
    """

    def __init__(self,
                 google_keys: Optional[List[str]] = None,
                 openai_keys: Optional[List[str]] = None,
                 openrouter_keys: Optional[List[str]] = None,
                 default_provider: ProviderType = ProviderType.GOOGLE,
                 google_default_model: str = "gemini-2.5-flash",
                 google_fallback_model: str = "gemini-1.5-flash",
                 openai_default_model: str = "gpt-4o",
                 openai_fallback_model: str = "gpt-4o-mini",
                 openai_base_url: Optional[str] = None,
                 openrouter_default_model: str = "google/gemini-2.5-flash",
                 openrouter_fallback_model: str = "google/gemini-1.5-flash"):
        """
        Initialize vision analyzer with provider configurations.

        Args:
            google_keys: List of Google API keys
            openai_keys: List of OpenAI API keys
            openrouter_keys: List of OpenRouter API keys
            default_provider: Default provider to use
            google_default_model: Default Google model
            google_fallback_model: Fallback Google model
            openai_default_model: Default OpenAI model
            openai_fallback_model: Fallback OpenAI model
            openai_base_url: Optional custom OpenAI base URL
            openrouter_default_model: Default OpenRouter model
            openrouter_fallback_model: Fallback OpenRouter model
        """
        self.default_provider = default_provider
        self.providers: Dict[ProviderType, BaseProvider] = {}

        # Initialize Google provider
        if google_keys:
            google_keys = [k for k in google_keys if k and k.strip()]
            if google_keys:
                self.providers[ProviderType.GOOGLE] = GoogleProvider(
                    google_keys, google_default_model, google_fallback_model
                )
                logger.info(f"Google provider initialized with {len(google_keys)} key(s)")

        # Initialize OpenAI provider
        if openai_keys:
            openai_keys = [k for k in openai_keys if k and k.strip()]
            if openai_keys:
                self.providers[ProviderType.OPENAI] = OpenAIProvider(
                    openai_keys, openai_default_model, openai_fallback_model, openai_base_url
                )
                logger.info(f"OpenAI provider initialized with {len(openai_keys)} key(s)")

        # Initialize OpenRouter provider
        if openrouter_keys:
            openrouter_keys = [k for k in openrouter_keys if k and k.strip()]
            if openrouter_keys:
                self.providers[ProviderType.OPENROUTER] = OpenRouterProvider(
                    openrouter_keys, openrouter_default_model, openrouter_fallback_model
                )
                logger.info(f"OpenRouter provider initialized with {len(openrouter_keys)} key(s)")

        if not self.providers:
            raise RuntimeError("No providers configured. Provide at least one API key.")

        if default_provider not in self.providers:
            # Fall back to first available
            self.default_provider = next(iter(self.providers))
            logger.warning(f"Default provider not available, using {self.default_provider.value}")

    def update_keys(self,
                    google_keys: Optional[List[str]] = None,
                    openai_keys: Optional[List[str]] = None,
                    openrouter_keys: Optional[List[str]] = None):
        """Update API keys for providers at runtime."""
        if google_keys is not None:
            google_keys = [k for k in google_keys if k and k.strip()]
            if google_keys:
                self.providers[ProviderType.GOOGLE] = GoogleProvider(
                    google_keys,
                    self.providers.get(ProviderType.GOOGLE, GoogleProvider([], "gemini-2.5-flash")).default_model,
                    self.providers.get(ProviderType.GOOGLE, GoogleProvider([], "gemini-2.5-flash")).fallback_model
                )
            elif ProviderType.GOOGLE in self.providers:
                del self.providers[ProviderType.GOOGLE]

        if openai_keys is not None:
            openai_keys = [k for k in openai_keys if k and k.strip()]
            if openai_keys:
                self.providers[ProviderType.OPENAI] = OpenAIProvider(
                    openai_keys,
                    self.providers.get(ProviderType.OPENAI, OpenAIProvider([], "gpt-4o")).default_model,
                    self.providers.get(ProviderType.OPENAI, OpenAIProvider([], "gpt-4o")).fallback_model,
                    self.providers.get(ProviderType.OPENAI, OpenAIProvider([], "gpt-4o")).base_url
                )
            elif ProviderType.OPENAI in self.providers:
                del self.providers[ProviderType.OPENAI]

        if openrouter_keys is not None:
            openrouter_keys = [k for k in openrouter_keys if k and k.strip()]
            if openrouter_keys:
                self.providers[ProviderType.OPENROUTER] = OpenRouterProvider(
                    openrouter_keys,
                    self.providers.get(ProviderType.OPENROUTER, OpenRouterProvider([], "google/gemini-2.5-flash")).default_model,
                    self.providers.get(ProviderType.OPENROUTER, OpenRouterProvider([], "google/gemini-2.5-flash")).fallback_model
                )
            elif ProviderType.OPENROUTER in self.providers:
                # Close old client
                old = self.providers[ProviderType.OPENROUTER]
                if hasattr(old, 'close'):
                    old.close()
                del self.providers[ProviderType.OPENROUTER]

        # Update default provider if needed
        if self.default_provider not in self.providers and self.providers:
            self.default_provider = next(iter(self.providers))

        logger.info(f"Providers updated. Available: {[p.value for p in self.providers.keys()]}")

    def get_available_providers(self) -> List[ProviderType]:
        """Get list of configured providers."""
        return list(self.providers.keys())

    def get_provider_models(self, provider: ProviderType) -> List[ModelInfo]:
        """Get available models for a provider."""
        return get_model_catalog(provider=provider, vision_required=True)

    def analyze_chart(self,
                      image_bytes: bytes,
                      symbol: str,
                      timeframe: str,
                      provider: Optional[ProviderType] = None,
                      model: Optional[str] = None) -> ChartAnalysis:
        """
        Analyze a chart image and return structured analysis.

        Args:
            image_bytes: Chart image as bytes (PNG)
            symbol: Trading symbol (will be normalized)
            timeframe: Chart timeframe (D1, H4, M15, M1)
            provider: Provider to use (defaults to default_provider)
            model: Specific model to use (defaults to provider default)

        Returns:
            ChartAnalysis object with structured results
        """
        import datetime

        start_time = time.time()
        provider = provider or self.default_provider

        if provider not in self.providers:
            raise ValueError(f"Provider {provider.value} not configured. Available: {[p.value for p in self.providers]}")

        # Get provider instance
        provider_instance = self.providers[provider]

        # Use default model if not specified
        if not model:
            model = provider_instance.default_model

        # Analyze
        raw_response, fallback_used = provider_instance.analyze(image_bytes, model)

        # Validate and structure response
        try:
            # Ensure required fields
            raw_response.setdefault("symbol", symbol)
            raw_response.setdefault("timeframe", timeframe)

            # Parse into Pydantic models
            market_structure = MarketStructure(**raw_response.get("market_structure", {}))
            trade_setup = TradeSetup(**raw_response.get("trade_setup", {}))

            analysis = ChartAnalysis(
                symbol=symbol,
                timeframe=timeframe,
                provider=provider,
                model=model,
                timestamp=datetime.datetime.utcnow().isoformat() + "Z",
                market_structure=market_structure,
                trade_setup=trade_setup,
                raw_response=raw_response,
                fallback_used=fallback_used,
                processing_time_ms=int((time.time() - start_time) * 1000)
            )

            return analysis

        except ValidationError as e:
            logger.error(f"Response validation failed: {e}")
            logger.debug(f"Raw response: {raw_response}")
            raise RuntimeError(f"Invalid response structure from model: {e}")

    def analyze_chart_from_file(self,
                                 image_path: Union[str, Path],
                                 symbol: str,
                                 timeframe: str,
                                 provider: Optional[ProviderType] = None,
                                 model: Optional[str] = None) -> ChartAnalysis:
        """Analyze chart from image file path."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        # Load and convert to PNG bytes
        with Image.open(path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            # Resize if too large (max 2048px on longest side)
            max_dim = 2048
            if max(img.size) > max_dim:
                ratio = max_dim / max(img.size)
                new_size = (int(img.width * ratio), int(img.height * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            from io import BytesIO
            buffer = BytesIO()
            img.save(buffer, format="PNG", optimize=True)
            image_bytes = buffer.getvalue()

        return self.analyze_chart(image_bytes, symbol, timeframe, provider, model)

    def close(self):
        """Cleanup resources."""
        for provider in self.providers.values():
            if hasattr(provider, 'close'):
                provider.close()


# =====================================================================
# Factory Function
# =====================================================================

def create_vision_analyzer_from_env() -> VisionAnalyzer:
    """Create VisionAnalyzer from environment variables."""
    import os
    from dotenv import load_dotenv

    load_dotenv()

    # Google keys
    google_keys = []
    for i in range(1, 4):
        key = os.getenv(f"GOOGLE_API_KEY_{i}")
        if key:
            google_keys.append(key)

    # OpenAI keys
    openai_keys = []
    key = os.getenv("OPENAI_API_KEY")
    if key:
        openai_keys.append(key)

    # OpenRouter keys
    openrouter_keys = []
    key = os.getenv("OPENROUTER_API_KEY")
    if key:
        openrouter_keys.append(key)
    # Additional keys from comma-separated
    extra_keys = os.getenv("OPENROUTER_API_KEYS", "")
    for k in extra_keys.split(","):
        k = k.strip()
        if k:
            openrouter_keys.append(k)

    # Default provider
    default_provider_str = os.getenv("DEFAULT_PROVIDER", "google").lower()
    default_provider = ProviderType(default_provider_str) if default_provider_str in ProviderType._value2member_map_ else ProviderType.GOOGLE

    return VisionAnalyzer(
        google_keys=google_keys or None,
        openai_keys=openai_keys or None,
        openrouter_keys=openrouter_keys or None,
        default_provider=default_provider,
        google_default_model=os.getenv("GOOGLE_DEFAULT_MODEL", "gemini-2.5-flash"),
        google_fallback_model=os.getenv("GOOGLE_FALLBACK_MODEL", "gemini-1.5-flash"),
        openai_default_model=os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o"),
        openai_fallback_model=os.getenv("OPENAI_FALLBACK_MODEL", "gpt-4o-mini"),
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        openrouter_default_model=os.getenv("OPENROUTER_DEFAULT_MODEL", "google/gemini-2.5-flash"),
        openrouter_fallback_model=os.getenv("OPENROUTER_FALLBACK_MODEL", "google/gemini-1.5-flash"),
    )


# =====================================================================
# CLI Test
# =====================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 4:
        print("Usage: python vision_analyzer.py <image_path> <symbol> <timeframe> [provider] [model]")
        sys.exit(1)

    image_path = sys.argv[1]
    symbol = sys.argv[2]
    timeframe = sys.argv[3]
    provider = ProviderType(sys.argv[4]) if len(sys.argv) > 4 else None
    model = sys.argv[5] if len(sys.argv) > 5 else None

    analyzer = create_vision_analyzer_from_env()
    try:
        result = analyzer.analyze_chart_from_file(image_path, symbol, timeframe, provider, model)
        print(json.dumps(result.model_dump(), indent=2, default=str))
    finally:
        analyzer.close()