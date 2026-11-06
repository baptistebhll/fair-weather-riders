"""Download the Divvy trip zips of paths.WINDOW into data/raw/divvy/ (resumable, each zip checked). The bucket's listing
stops at 2024-11, so later months are found by probing their file names."""
import re, time, zipfile, datetime, json, subprocess
from concurrent.futures import ThreadPoolExecutor
import requests

BASE = "https://divvy-tripdata.s3.amazonaws.com/"
from src.utils import paths
RAW = paths.DIVVY_RAW
RAW.mkdir(parents=True, exist_ok=True)

def listed():
    """Keys, dates and sizes of every zip in the bucket's (stale) S3 listing."""
    keys, tok = [], None
    while True:
        p = {"list-type": "2"}
        if tok: p["continuation-token"] = tok
        x = requests.get(BASE, params=p, timeout=60).text
        keys += re.findall(r"<Key>([^<]+)</Key><LastModified>([^<]+)</LastModified><ETag>[^<]+</ETag><Size>(\d+)</Size>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)", x)
        if "<IsTruncated>true" in x and m: tok = m.group(1)
        else: break
    return {k: int(s) for k, _, s in keys if k.endswith(".zip")}

def probe(start="202412", end="202505"):
    """Monthly zips missing from the listing, found by asking for each file name: {key: size}."""
    out = {}
    y, m = int(start[:4]), int(start[4:])
    while f"{y}{m:02d}" <= end:
        k = f"{y}{m:02d}-divvy-tripdata.zip"
        r = requests.head(BASE + k, timeout=30)
        if r.status_code == 200:
            out[k] = int(r.headers["Content-Length"])
        m += 1
        if m == 13: y, m = y + 1, 1
    return out

def ok_zip(p):
    """True if the zip opens and every member passes its CRC check."""
    try:
        with zipfile.ZipFile(p) as z:
            return z.testzip() is None
    except Exception:
        return False

def get(k, size):
    """Download one zip with curl (resumed on slow connections) unless a complete copy is already there."""
    dst = RAW / k
    if dst.exists() and dst.stat().st_size == size and ok_zip(dst):
        return "skip"
    tmp = dst.with_suffix(".part")
    # S3 edge throughput varies wildly per connection (0.1-3 MB/s); curl aborts
    # connections slower than 250 kB/s over 15 s and resumes (-C -) on a new one.
    for attempt in range(8):
        try:
            subprocess.run(["curl", "-s", "-f", "-L", "-C", "-", "--speed-limit", "250000",
                            "--speed-time", "15", "-m", "900", "-o", str(tmp), BASE + k],
                           check=False)
            if not tmp.exists() or tmp.stat().st_size < size:
                raise IOError(f"incomplete {tmp.stat().st_size if tmp.exists() else 0}/{size}")
            if tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            if not ok_zip(tmp):
                raise IOError("zip integrity test failed")
            tmp.rename(dst)
            return "ok"
        except Exception as e:
            print(f"  attempt {attempt+1} for {k}: {e}", flush=True)
            if tmp.exists() and tmp.stat().st_size > size:
                tmp.unlink()
            time.sleep(2 * (attempt + 1))
    return "FAILED"

if __name__ == "__main__":
    L = listed(); P = probe()
    first, last = paths.WINDOW[0][:7].replace("-", ""), "202505"
    allk = {k: n for k, n in {**L, **P}.items() if first <= k[:6] <= last}
    manifest = []
    def job(k):
        st = get(k, allk[k])
        print(f"{st:6s} {k} {allk[k]/1e6:.1f} MB", flush=True)
        return {"key": k, "bytes": allk[k], "listed": k in L, "status": st}
    with ThreadPoolExecutor(6) as ex:
        manifest = list(ex.map(job, sorted(allk, key=lambda k: -allk[k])))
    manifest.sort(key=lambda m: m["key"])
    (RAW / "_manifest.json").write_text(json.dumps({
        "downloaded_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
        "source": BASE, "files": manifest}, indent=1))
    tot = sum(m["bytes"] for m in manifest)
    print(f"DONE {len(manifest)} files, {tot/1e9:.3f} GB, failed={sum(m['status']=='FAILED' for m in manifest)}")
