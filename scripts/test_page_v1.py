"""Headless test of the page with the YAMNet model.

Usage: python test_page_v1.py BASE_URL FAKE_MIC_WAV TFJS_LOCAL_FILE file1 [file2 ...]
"""
import sys, asyncio
from playwright.async_api import async_playwright

base, fake_wav, tfjs, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={fake_wav}", "--autoplay-policy=no-user-gesture-required"])
        ctx = await b.new_context(viewport={"width": 390, "height": 844}, permissions=["microphone"])
        await ctx.route("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
                        lambda r: r.fulfill(path=tfjs, content_type="application/javascript"))
        pg = await ctx.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto(base)
        await pg.wait_for_function("/ready|basic/.test(document.getElementById('model-state').textContent)", timeout=120000)
        print("MODEL:", await pg.inner_text("#model-state"))
        await pg.click("#t-file")
        for f in files:
            await pg.set_input_files("#f-in", f)
            await pg.wait_for_function("/long/.test(document.getElementById('f-out').textContent)", timeout=180000)
            print("FILE", f.split('/')[-1], "->", (await pg.inner_text("#f-out")).replace("\n\n", " | "))
        await pg.click("#t-listen")
        await pg.click("#go")
        await pg.wait_for_timeout(40000)
        print("LIVE hears:", await pg.inner_text("#hears"), "| whistles:", await pg.inner_text("#w-count"),
              "| burner:", await pg.inner_text("#b-state"))
        await pg.screenshot(path="shot_v1.png", full_page=True)
        print("PAGE ERRORS:", errs)
        await b.close()

asyncio.run(main())
