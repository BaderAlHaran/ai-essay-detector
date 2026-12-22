import os
import time

from playwright.sync_api import sync_playwright


URL = os.environ["APP_URL"]
TITLE = "AI-Generated Essay Detector"
WAKE = "get this app back up"


def find_text(page, text):
    for frame in page.frames:
        try:
            found = frame.get_by_text(text)
            if found.count() > 0:
                return found.first
        except Exception:
            pass
    return None


with sync_playwright() as p:
    browser = p.chromium.launch(channel=os.environ.get("BROWSER", "chrome"))
    page = browser.new_page()
    page.goto(URL, timeout=120000)
    awake = False
    start = time.time()
    while time.time() - start < 480:
        if find_text(page, TITLE):
            awake = True
            break
        button = find_text(page, WAKE)
        if button:
            print("app was asleep, waking it up")
            button.click()
            page.wait_for_timeout(15000)
        page.wait_for_timeout(3000)
    if awake:
        page.wait_for_timeout(20000)
    browser.close()

if not awake:
    raise SystemExit("the app did not load")
print("app is awake")
