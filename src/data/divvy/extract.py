"""Step 1: unzip the trip zips of paths.WINDOW into _work/csv/ and write _work/survey.csv (header, line count and guessed
role of each file). Other zips in data/raw/divvy/ are ignored."""
import zipfile, csv, subprocess
from pathlib import Path

from src.utils import paths
ROOT = paths.DIVVY
RAW, CSV = paths.DIVVY_RAW, ROOT / "_work" / "csv"
CSV.mkdir(parents=True, exist_ok=True)

rows = []
for z in sorted(z for z in RAW.glob("*.zip") if paths.in_window(z.name)):
    out = CSV / z.stem
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            if m.is_dir() or "__MACOSX" in m.filename or Path(m.filename).name.startswith("."):
                continue
            dst = out / Path(m.filename).name
            if not (dst.exists() and dst.stat().st_size == m.file_size):
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(dst, "wb") as f:
                    while chunk := src.read(1 << 22):
                        f.write(chunk)
            if dst.suffix.lower() != ".csv":
                rows.append(dict(zip=z.name, file=dst.name, bytes=m.file_size, role="non-csv", header="", nlines="", first=""))
                continue
            with open(dst, "rb") as f:
                head = f.readline().decode("utf-8-sig", "replace").strip()
                first = f.readline().decode("utf-8", "replace").strip()
            nl = int(subprocess.run(["wc", "-l", str(dst)], capture_output=True, text=True).stdout.split()[0])
            h = head.lower()
            role = "stations" if ("latitude" in h and "trip" not in h and "ride" not in h) else ("trips" if ("start" in h or "rental" in h) else "other")
            rows.append(dict(zip=z.name, file=dst.name, bytes=m.file_size, role=role, header=head, nlines=nl, first=first[:200]))
            print(f"{z.name:40s} {dst.name:45s} {role:8s} {nl:>9d}", flush=True)

with open(ROOT / "_work" / "survey.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
