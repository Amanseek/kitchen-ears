import sys, asyncio
from playwright.async_api import async_playwright

page_path, fake_wav, files = sys.argv[1], sys.argv[2], sys.argv[3:]


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={fake_wav}", "--autoplay-policy=no-user-gesture-required"])
        ctx = await b.new_context(viewport={"width": 390, "height": 844}, permissions=["microphone"])
        pg = await ctx.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        await pg.goto("http://localhost:8765/" + page_path)

        # file check tab
        await pg.click("#t-file")
        for f in files:
            await pg.set_input_files("#f-in", f)
            await pg.wait_for_function("!document.getElementById('f-out').textContent.includes('Reading')", timeout=60000)
            print("FILE", f, "->", await pg.inner_text("#f-out"))
        await pg.screenshot(path="shot_file.png", full_page=True)

        # live listen with fake mic (plays the test wav on a loop)
        await pg.click("#t-listen")
        await pg.click("#go")
        await pg.wait_for_timeout(50000)
        print("LIVE whistles:", await pg.inner_text("#w-count"), "| burner:", await pg.inner_text("#b-state"),
              "| status:", await pg.inner_text("#status"))
        await pg.screenshot(path="shot_listen.png", full_page=True)

        # record 4 s
        await pg.click("#t-record")
        await pg.click("[data-l=cooker]")
        await pg.click("#r-go")
        await pg.wait_for_timeout(4000)
        await pg.click("#r-whistle")
        async with pg.expect_download() as dl:
            await pg.click("#r-go")
        d = await dl.value
        await d.save_as("rec_test.wav")
        print("REC saved:", d.suggested_filename)
        await pg.screenshot(path="shot_record.png", full_page=True)
        print("ERRORS:", errs)
        await b.close()

asyncio.run(main())
