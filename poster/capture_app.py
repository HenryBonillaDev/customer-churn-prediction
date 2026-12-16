import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

CHROME = "/usr/bin/google-chrome"

out = sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch(**({"executable_path": CHROME} if Path(CHROME).exists() else {}))
    pg = b.new_page(viewport={"width": 1440, "height": 2300}, device_scale_factor=2)
    errors = []
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.goto("http://localhost:8501", wait_until="networkidle")
    pg.wait_for_selector("text=Probabilidad de abandono", timeout=60000)
    pg.wait_for_timeout(3000)

    pg.get_by_role("combobox").first.click()
    pg.keyboard.type("3797-FKOGQ"); pg.wait_for_timeout(800); pg.keyboard.press("Enter")
    pg.wait_for_timeout(4000)
    pg.screenshot(path=f"{out}/app_simulador.png", full_page=True)

    for i, name in enumerate(["comparativa", "lotes", "datos"], start=1):
        pg.get_by_role("tab").nth(i).click()
        pg.wait_for_timeout(5000)
        pg.screenshot(path=f"{out}/app_{name}.png", full_page=True)
    exc = pg.locator("[data-testid='stException']").count()
    print("excepciones:", exc, "| errores consola:", errors[:5])
    b.close()

from PIL import Image, ImageChops
for n in ["simulador", "comparativa", "lotes", "datos"]:
    im = Image.open(f"{out}/app_{n}.png").convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    im.crop((0, 0, im.width, min(im.height, bbox[3] + 60))).save(f"{out}/app_{n}.png")
