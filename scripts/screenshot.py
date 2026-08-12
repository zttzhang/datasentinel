"""Render the running Streamlit app and save a demo screenshot.

Drives the *system* Chrome (no extra browser download): opens the dashboard,
clicks "Run health check" on the bundled sample data, waits for the BLOCK
report, and writes docs/demo.png.

Run (with Streamlit already serving on :8502):
  .venv/Scripts/python.exe scripts/screenshot.py
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

USE_LLM = "--llm" in sys.argv
URL = "http://localhost:8502"
OUT = (Path(__file__).resolve().parent.parent / "docs"
       / ("demo_llm.png" if USE_LLM else "demo.png"))
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

OUT.parent.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    try:
        browser = p.chromium.launch(channel="chrome", headless=True)
    except Exception:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)

    page = browser.new_page(viewport={"width": 1500, "height": 1300},
                            device_scale_factor=2)
    page.goto(URL, wait_until="networkidle")

    # "Use bundled sample data" is on by default. Optionally enable the LLM layer.
    if USE_LLM:
        page.get_by_text("Run LLM semantic layer").click()
    page.get_by_role("button", name="Run health check").click()

    # Wait for the verdict + findings to render.
    page.get_by_text("do not deliver").wait_for(timeout=45000)
    page.get_by_text("Findings").first.wait_for(timeout=45000)
    page.wait_for_timeout(2500)  # let tables paint

    page.screenshot(path=str(OUT), full_page=True)
    browser.close()

print(f"Saved screenshot -> {OUT}")
