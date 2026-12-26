import ipaddress
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import streamlit as st
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from predict_emotion import (
    load_tokenizer_and_model,
    predict_emotion,
)

load_dotenv(Path(__file__).with_name(".env"))
CRAWL4AI_API_KEY = os.getenv("CRAWL4AI_API_KEY", "").strip()

# -------------------------------------------------
# MODEL LOADING
# -------------------------------------------------

MODEL_DIR = str(Path(__file__).resolve().parent / "models")
loaded_model, loaded_tokenizer = load_tokenizer_and_model(MODEL_DIR)

if loaded_model is None or loaded_tokenizer is None:
    st.warning("Model or tokenizer not found.")


def is_url(value: str) -> bool:
    candidate = value.strip()
    if not candidate or any(character.isspace() for character in candidate):
        return False

    if "://" not in candidate:
        candidate = f"https://{candidate}"

    try:
        parsed = urlsplit(candidate)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return False
        parsed.port
        try:
            ipaddress.ip_address(parsed.hostname)
            return True
        except ValueError:
            return "." in parsed.hostname or parsed.hostname.lower() == "localhost"
    except ValueError:
        return False


def crawl4ai_fetch(url: str, api_key: str) -> str:
    normalized_url = url if "://" in url else f"https://{url}"
    request = Request(
        "https://api.crawl4ai.com/tools/scrape",
        data=json.dumps(
            {"url": normalized_url, "format": "md", "timeout": 90}
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Crawl4AI Cloud returned HTTP {error.code}: "
            f"{details or error.reason}"
        ) from error
    except URLError as error:
        raise RuntimeError(f"Could not reach Crawl4AI Cloud: {error.reason}") from error
    except TimeoutError as error:
        raise RuntimeError("Crawl4AI Cloud request timed out.") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("Crawl4AI Cloud returned an invalid response.") from error

    data = result.get("data") if isinstance(result, dict) else None
    markdown = data.get("markdown") if isinstance(data, dict) else None
    if not isinstance(markdown, str) or not markdown.strip():
        if isinstance(result, dict):
            message = result.get("error") or result.get("detail")
        else:
            message = None
        raise RuntimeError(message or "Crawl4AI Cloud returned no page content.")

    return markdown


def extract_relevant_text(raw_text: str, url: str) -> str:
    lines = [l.strip() for l in raw_text.splitlines() if l.strip()]

    blocks = []
    current = []

    # 1️⃣ Build paragraph blocks
    for line in lines:
        if len(line) < 5:
            if current:
                blocks.append(" ".join(current))
                current = []
        else:
            current.append(line)

    if current:
        blocks.append(" ".join(current))

    filtered = []

    # 2️⃣ Site-aware filtering
    if "imdb.com" in url:
        for b in blocks:
            if len(b) > 80 and not b.lower().startswith("helpful"):
                filtered.append(b)
    elif any(site in url for site in ["amazon.", "flipkart.", "myntra."]):
        for b in blocks:
            if len(b) > 60 and "out of 5" not in b.lower():
                filtered.append(b)
    elif any(site in url for site in ["twitter.com", "x.com"]):
        for b in blocks:
            if len(b) > 20 and not b.startswith("@"):
                filtered.append(b)
    elif "reddit.com" in url:
        for b in blocks:
            if len(b) > 40 and not b.lower().startswith("level"):
                filtered.append(b)
    else:
        # 🔥 Generic fallback
        for b in blocks:
            if len(b) > 80:
                filtered.append(b)

    # 3️⃣ Absolute fallback (VERY IMPORTANT)
    if not filtered:
        filtered = [b for b in blocks if len(b) > 100]

    if not filtered:
        return ""

    # 4️⃣ Deduplicate while preserving order
    seen = set()
    unique = []
    for b in filtered:
        if b not in seen:
            unique.append(b)
            seen.add(b)

    return "\n\n".join(unique)


def universal_review_scraper(url: str, api_key: str) -> str:
    raw_text = crawl4ai_fetch(url, api_key)
    clean_text = extract_relevant_text(raw_text, url)

    if not clean_text.strip():
        raise RuntimeError("No review or post text found on the page.")

    return clean_text


# -------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------

st.title("Web Sentiment Analyzer")
st.write("Enter URL or paste text.")

user_input = st.text_area("URL or text", height=100)

if st.button("Analyze Emotion"):
    if not user_input.strip():
        st.warning("Please enter a URL or text.")
        st.stop()

    if is_url(user_input):
        if not CRAWL4AI_API_KEY:
            st.error("Set CRAWL4AI_API_KEY in your .env file to scrape URLs.")
            st.stop()

        with st.spinner("Scraping webpage with Crawl4AI Cloud..."):
            try:
                content = universal_review_scraper(
                    user_input.strip(), CRAWL4AI_API_KEY
                )
            except RuntimeError as error:
                st.error(f"Scraping failed: {error}")
                st.stop()

        st.subheader("Scraped Content")
        st.markdown(content)
    else:
        content = user_input.strip()

    with st.spinner("Predicting emotion..."):
        try:
            emotion = predict_emotion(
                content,
                loaded_model,
                loaded_tokenizer,
            )

            if isinstance(emotion, str) and emotion.startswith("Error"):
                st.error(emotion)
            else:
                st.subheader("Predicted Emotion")
                st.success(emotion)

        except Exception as error:
            st.error(f"Prediction failed: {error}")
