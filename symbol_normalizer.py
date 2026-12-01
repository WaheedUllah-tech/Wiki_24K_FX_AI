"""
Symbol normalization utilities for Wiki_24K_FX_AI.

Maps broker-specific symbol variants to canonical base symbols
for consistent analysis across different brokers/platforms.
"""

from typing import Dict, Optional, Set
from functools import lru_cache


# Canonical base symbols supported by the analyzer
BASE_SYMBOLS: Set[str] = {
    "XAUUSD", "XAGUSD", "EURUSD", "GBPUSD",
    "USDJPY", "USDCAD", "BTCUSD"
}


# Mapping from broker variants to canonical base symbols
# Keys are normalized (uppercase, no special chars except . _ -)
BROKER_VARIANT_MAP: Dict[str, str] = {
    # XAUUSD (Gold) variants
    "XAUUSD": "XAUUSD",
    "XAUUSD.X": "XAUUSD",
    "XAUUSD.M": "XAUUSD",
    "XAUUSD.M.": "XAUUSD",
    "XAUUSD.MICRO": "XAUUSD",
    "XAUUSD.STANDARD": "XAUUSD",
    "XAUUSD.PRO": "XAUUSD",
    "XAUUSD.ECN": "XAUUSD",
    "XAUUSD.RAW": "XAUUSD",
    "GOLD": "XAUUSD",
    "GOLD.X": "XAUUSD",
    "GOLD.M": "XAUUSD",
    "XAU/USD": "XAUUSD",

    # XAGUSD (Silver) variants
    "XAGUSD": "XAGUSD",
    "XAGUSD.X": "XAGUSD",
    "XAGUSD.M": "XAGUSD",
    "XAGUSD.MICRO": "XAGUSD",
    "SILVER": "XAGUSD",
    "SILVER.X": "XAGUSD",
    "SILVER.M": "XAGUSD",
    "XAG/USD": "XAGUSD",

    # EURUSD variants
    "EURUSD": "EURUSD",
    "EURUSD.X": "EURUSD",
    "EURUSD.M": "EURUSD",
    "EURUSD.MICRO": "EURUSD",
    "EUR/USD": "EURUSD",
    "EUR.USD": "EURUSD",
    "EUR_USD": "EURUSD",

    # GBPUSD variants
    "GBPUSD": "GBPUSD",
    "GBPUSD.X": "GBPUSD",
    "GBPUSD.M": "GBPUSD",
    "GBPUSD.MICRO": "GBPUSD",
    "GBP/USD": "GBPUSD",
    "GBP.USD": "GBPUSD",
    "GBP_USD": "GBPUSD",

    # USDJPY variants
    "USDJPY": "USDJPY",
    "USDJPY.X": "USDJPY",
    "USDJPY.M": "USDJPY",
    "USDJPY.MICRO": "USDJPY",
    "USD/JPY": "USDJPY",
    "USD.JPY": "USDJPY",
    "USD_JPY": "USDJPY",

    # USDCAD variants
    "USDCAD": "USDCAD",
    "USDCAD.X": "USDCAD",
    "USDCAD.M": "USDCAD",
    "USDCAD.MICRO": "USDCAD",
    "USD/CAD": "USDCAD",
    "USD.CAD": "USDCAD",
    "USD_CAD": "USDCAD",

    # BTCUSD variants
    "BTCUSD": "BTCUSD",
    "BTCUSD.X": "BTCUSD",
    "BTCUSD.M": "BTCUSD",
    "BTC/USD": "BTCUSD",
    "BTC.USD": "BTCUSD",
    "BTC_USD": "BTCUSD",
    "BITCOIN": "BTCUSD",
    "BTC": "BTCUSD",
}


def normalize_symbol(symbol: str) -> str:
    """
    Normalize a broker symbol to its canonical base symbol.

    Args:
        symbol: Raw symbol from broker/user input (e.g., "XAUUSD.x", "EUR/USD")

    Returns:
        Canonical base symbol (e.g., "XAUUSD", "EURUSD")
    """
    if not symbol or not isinstance(symbol, str):
        return ""

    # Normalize: uppercase, strip whitespace
    normalized = symbol.strip().upper()

    # Direct lookup
    if normalized in BROKER_VARIANT_MAP:
        return BROKER_VARIANT_MAP[normalized]

    # Try removing common suffixes
    for suffix in [".X", ".M", ".MICRO", ".STANDARD", ".PRO", ".ECN", ".RAW"]:
        if normalized.endswith(suffix):
            base = normalized[:-len(suffix)]
            if base in BROKER_VARIANT_MAP:
                return BROKER_VARIANT_MAP[base]
            if base in BASE_SYMBOLS:
                return base

    # Try replacing separators
    for sep in ["/", ".", "_", "-"]:
        if sep in normalized:
            no_sep = normalized.replace(sep, "")
            if no_sep in BROKER_VARIANT_MAP:
                return BROKER_VARIANT_MAP[no_sep]
            if no_sep in BASE_SYMBOLS:
                return no_sep

    # Return as-is if it's a known base symbol
    if normalized in BASE_SYMBOLS:
        return normalized

    # Unknown symbol - return normalized version
    return normalized


def is_supported_symbol(symbol: str) -> bool:
    """Check if a symbol (raw or normalized) is supported."""
    normalized = normalize_symbol(symbol)
    return normalized in BASE_SYMBOLS


def get_supported_symbols() -> list[str]:
    """Get list of all supported canonical base symbols."""
    return sorted(BASE_SYMBOLS)


def get_all_variants() -> Dict[str, str]:
    """Get the full broker variant mapping."""
    return BROKER_VARIANT_MAP.copy()


@lru_cache(maxsize=128)
def cached_normalize(symbol: str) -> str:
    """Cached version of normalize_symbol for repeated lookups."""
    return normalize_symbol(symbol)