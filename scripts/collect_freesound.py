"""Collect training clips from Freesound search results (CC0 and CC BY only).

Usage: python collect_freesound.py OUT_DIR
Writes OUT_DIR/<class>/<id>.mp3 and OUT_DIR/credits.csv
"""
import csv, html, os, re, subprocess, sys, time, urllib.parse

# class -> search queries (different pots, cookers and rooms on purpose)
QUERIES = {
    "boiling": ["boiling water pot", "boiling water pan", "boiling milk", "boiling kettle stove", "pot boiling stove",
                "boiling pasta water", "rolling boil", "simmering pot"],
    "heating": ["water heating before boil", "kettle heating", "water about to boil", "pot heating up stove"],
    "whistle": ["pressure cooker whistle", "pressure cooker", "kettle whistle", "whistling kettle", "steam whistle kitchen"],
    "steam": ["steam hiss", "pressure cooker steam", "steam release valve", "hissing steam"],
    "flame": ["gas stove burner", "gas burner flame", "gas hob", "stove flame burning", "gas cooker"],
    "frying": ["frying pan", "sizzling oil", "frying onions", "deep frying", "pan sizzle"],
    "other": ["kitchen ambience", "people talking kitchen", "television background", "radio talk background",
              "mixer grinder", "blender kitchen", "washing dishes", "cutlery dishes", "chopping vegetables",
              "exhaust fan", "ceiling fan", "room tone", "conversation indoor", "music radio room"],
}
LICENCES = {"Creative Commons 0": "CC0", "Attribution": "CC BY"}
PER_QUERY = 5
MIN_S, MAX_S = 3, 240


def get(url):
    r = subprocess.run(["curl", "-sSL", "--max-time", "40", url], capture_output=True)
    return r.stdout.decode("utf-8", "ignore") if r.returncode == 0 else ""


def results(page):
    out = []
    for m in re.finditer(r'<div\s+class="bw-player"([^>]+)>', page):
        a = dict(re.findall(r'data-([a-z0-9-]+)="([^"]*)"', m.group(1)))
        if "sound-id" in a and "mp3" in a:
            out.append(a)
    return out


def fetch(job):
    cls, sid, mp3, out = job
    path = f"{out}/{cls}/{sid}.mp3"
    if os.path.exists(path) and os.path.getsize(path) > 5000:
        return True
    r = subprocess.run(["curl", "-sSL", "--max-time", "90", "-o", path, "-w", "%{http_code}", mp3],
                       capture_output=True, text=True)
    ok = r.stdout.strip() == "200" and os.path.exists(path) and os.path.getsize(path) > 5000
    if not ok and os.path.exists(path):
        os.remove(path)
    return ok


def main(out):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(out, exist_ok=True)
    seen, rows, jobs = set(), [], []
    searches = [(cls, q, lic) for cls, qs in QUERIES.items() for q in qs for lic in LICENCES]
    with ThreadPoolExecutor(6) as ex:
        pages = list(ex.map(lambda s: get("https://freesound.org/search/?" + urllib.parse.urlencode(
            {"q": s[1], "f": f'license:"{s[2]}"'})), searches))
    count = {}
    for (cls, q, lic), page in zip(searches, pages):
        os.makedirs(f"{out}/{cls}", exist_ok=True)
        for a in results(page):
            if count.get((cls, q), 0) >= PER_QUERY:
                break
            sid, dur = a["sound-id"], float(a.get("duration", "0") or 0)
            if sid in seen or not (MIN_S <= dur <= MAX_S):
                continue
            seen.add(sid); count[(cls, q)] = count.get((cls, q), 0) + 1
            jobs.append((cls, sid, html.unescape(a["mp3"]).replace("-lq.mp3", "-hq.mp3"), out))
            rows.append([cls, sid, q, a.get("username", ""), LICENCES[lic], f"https://freesound.org/s/{sid}/", round(dur, 1)])
    print("found", len(jobs), "clips; downloading", flush=True)
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(fetch, jobs))
    rows = [r for r, k in zip(rows, ok) if k]
    with open(f"{out}/credits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "id", "query", "author", "licence", "url", "seconds"])
        w.writerows(rows)
    for cls in QUERIES:
        print(f"{cls:8s} {sum(1 for r in rows if r[0] == cls)}")
    print("total clips:", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
