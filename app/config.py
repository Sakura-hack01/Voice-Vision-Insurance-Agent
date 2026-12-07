"""Configuration, locale registry, and reference object dimensions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env", override=False)

DATA_DIR = ROOT_DIR / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class LocaleConfig:
    country_code: str
    country_name: str
    currency: str
    currency_symbol: str
    google_books_country: str
    new_retail_domains: tuple[str, ...]
    used_retail_domains: tuple[str, ...]
    language: str = "en"


LOCALES: dict[str, LocaleConfig] = {
    "US": LocaleConfig(
        country_code="US",
        country_name="United States",
        currency="USD",
        currency_symbol="$",
        google_books_country="US",
        new_retail_domains=("bookshop.org", "barnesandnoble.com", "amazon.com", "target.com"),
        used_retail_domains=("abebooks.com", "thriftbooks.com", "powells.com", "ebay.com"),
    ),
    "GB": LocaleConfig(
        country_code="GB",
        country_name="United Kingdom",
        currency="GBP",
        currency_symbol="£",
        google_books_country="GB",
        new_retail_domains=("waterstones.com", "blackwells.co.uk", "bookshop.org", "amazon.co.uk"),
        used_retail_domains=("abebooks.co.uk", "wob.com", "awesomebooks.com", "ebay.co.uk"),
    ),
    "IN": LocaleConfig(
        country_code="IN",
        country_name="India",
        currency="INR",
        currency_symbol="₹",
        google_books_country="IN",
        new_retail_domains=("amazon.in", "bookswagon.com", "flipkart.com", "crossword.in"),
        used_retail_domains=("bookchor.com", "abebooks.com", "usedbooksfactory.com"),
    ),
    "CA": LocaleConfig(
        country_code="CA",
        country_name="Canada",
        currency="CAD",
        currency_symbol="C$",
        google_books_country="CA",
        new_retail_domains=("indigo.ca", "amazon.ca", "bookshop.org"),
        used_retail_domains=("abebooks.com", "bmvbooks.com", "ebay.ca"),
    ),
    "AU": LocaleConfig(
        country_code="AU",
        country_name="Australia",
        currency="AUD",
        currency_symbol="A$",
        google_books_country="AU",
        new_retail_domains=("booktopia.com.au", "readings.com.au", "amazon.com.au"),
        used_retail_domains=("abebooks.com", "worldofbooks.com", "ebay.com.au"),
    ),
    "DE": LocaleConfig(
        country_code="DE",
        country_name="Germany",
        currency="EUR",
        currency_symbol="€",
        google_books_country="DE",
        new_retail_domains=("thalia.de", "hugendubel.de", "amazon.de"),
        used_retail_domains=("medimops.de", "booklooker.de", "abebooks.de"),
        language="de",
    ),
}

# Known physical reference object dimensions in cm (width, height)
REFERENCE_OBJECTS_CM: dict[str, tuple[float, float]] = {
    "credit_card": (8.56, 5.398),
    "a4_sheet": (21.0, 29.7),
    "us_letter": (21.59, 27.94),
    "sticky_note": (7.62, 7.62),
    "aruco_10cm": (10.0, 10.0),
    "aruco_8cm": (8.0, 8.0),
}

# Common verified bookcase standards (outer_w_cm, inner_w_cm, h_cm, d_cm)
KNOWN_BOOKCASES_CM: dict[str, dict[str, float]] = {
    "ikea_billy_80": {"w": 80.0, "inner_w": 76.0, "h": 202.0, "d": 28.0},
    "ikea_billy_40": {"w": 40.0, "inner_w": 36.0, "h": 202.0, "d": 28.0},
    "ikea_kallax_4x4": {"w": 147.0, "inner_w": 134.0, "h": 147.0, "d": 39.0},
    "ikea_kallax_2x4": {"w": 77.0, "inner_w": 68.0, "h": 147.0, "d": 39.0},
}

# Standard publishing trim sizes (width_cm, height_cm) used ONLY when a resolved ISBN lacks physical_dimensions
STANDARD_BOOK_FORMATS_CM: dict[str, tuple[float, float]] = {
    "mass_market_paperback": (10.8, 17.5),
    "b_format_paperback": (13.0, 19.8),
    "trade_paperback": (15.2, 22.9),
    "royal_octavo_hardcover": (15.6, 23.4),
    "quarto_art_book": (21.6, 27.9),
}


def get_locale(country: str | None = None, currency: str | None = None) -> LocaleConfig:
    code = (country or os.getenv("DEFAULT_COUNTRY", "US")).strip().upper()
    if code in LOCALES:
        cfg = LOCALES[code]
        if currency and currency.strip().upper() != cfg.currency:
            return LocaleConfig(
                country_code=cfg.country_code,
                country_name=cfg.country_name,
                currency=currency.strip().upper(),
                currency_symbol=currency.strip().upper() + " ",
                google_books_country=cfg.google_books_country,
                new_retail_domains=cfg.new_retail_domains,
                used_retail_domains=cfg.used_retail_domains,
                language=cfg.language,
            )
        return cfg
    cur = (currency or os.getenv("DEFAULT_CURRENCY", "USD")).strip().upper()
    return LocaleConfig(
        country_code=code or "US",
        country_name=code or "United States",
        currency=cur,
        currency_symbol=cur + " ",
        google_books_country=code if len(code) == 2 else "US",
        new_retail_domains=("amazon.com", "bookshop.org"),
        used_retail_domains=("abebooks.com", "ebay.com"),
    )


def get_model_settings() -> dict[str, object]:
    fallbacks_raw = os.getenv(
        "LIBRARY_LIVE_FALLBACK_MODELS",
        "gemini-4-live,gemini-3.8-live,gemini-3.1-flash-live-preview,gemini-2.5-flash-live-preview",
    )
    fallbacks = [m.strip() for m in fallbacks_raw.split(",") if m.strip()]
    primary_live = os.getenv("LIBRARY_LIVE_MODEL", "gemini-3.8-live").strip()
    if primary_live not in fallbacks:
        fallbacks.insert(0, primary_live)
    return {
        "live_model": primary_live,
        "live_fallbacks": fallbacks,
        "vision_model": os.getenv("LIBRARY_VISION_MODEL", "gemini-3.8-flash").strip(),
        "search_model": os.getenv("LIBRARY_SEARCH_MODEL", "gemini-3.8-flash").strip(),
        "voice": os.getenv("LIBRARY_VOICE", "Kore").strip(),
        "appraisal_threshold_usd": float(os.getenv("APPRAISAL_THRESHOLD_USD", "150.0")),
        "default_hfov_deg": float(os.getenv("DEFAULT_CAMERA_HFOV_DEG", "66.0")),
        "default_aruco_cm": float(os.getenv("DEFAULT_ARUCO_SIZE_CM", "10.0")),
    }
