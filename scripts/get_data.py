#!/usr/bin/env python3
"""Download the public UCI dataset and check that it is the file used in the study.

  python scripts/get_data.py                   download, verify, save to data/raw/
  python scripts/get_data.py --from-file PATH  verify a CSV or UCI zip you downloaded yourself, then save it
  python scripts/get_data.py --check-only      verify without saving anything

Only the file hash, header and row count are examined. No row or label is printed.
"""
import argparse, csv, hashlib, io, json, os, sys, urllib.request, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ospi_canon import HEADER  # expected column names, in order

URL = "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip"
NAME = "online_shoppers_intention.csv"
N_ROWS = 12330
DEST = os.path.join(ROOT, "data", "raw", NAME)


def expected_sha():
    with open(os.path.join(ROOT, "data", "splits", "split_meta.json")) as f:
        return json.load(f)["raw_sha256"]


def extract_csv(blob):
    """Return the CSV bytes from either the UCI zip archive or the CSV itself."""
    if blob[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            if NAME not in z.namelist():
                raise ValueError(f"{NAME} is not in the archive: {z.namelist()}")
            return z.read(NAME)
    return blob


def validate(data, sha, n_rows=N_ROWS):
    """Raise ValueError unless the bytes are the expected dataset."""
    found = hashlib.sha256(data).hexdigest()
    if found != sha:
        raise ValueError(f"SHA-256 mismatch\n  expected {sha}\n  found    {found}")
    rows = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
    header = next(rows)
    if header != HEADER:
        raise ValueError(f"unexpected columns: {header}")
    widths = [len(r) for r in rows]
    if len(widths) != n_rows or set(widths) != {len(HEADER)}:
        raise ValueError(f"expected {n_rows} rows of {len(HEADER)} columns, found {len(widths)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-file")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if a.from_file:
        with open(a.from_file, "rb") as f:
            blob = f.read()
    else:
        print("downloading", URL)
        with urllib.request.urlopen(URL, timeout=120) as r:
            blob = r.read()
    try:
        data = extract_csv(blob)
        validate(data, expected_sha())
    except (ValueError, zipfile.BadZipFile, UnicodeDecodeError) as e:
        sys.exit(f"FAIL: {e}")
    print(f"PASS: SHA-256, {len(HEADER) - 1} predictors plus target, {N_ROWS} sessions")
    if a.check_only:
        print("nothing saved (--check-only)")
        return
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    with open(DEST, "wb") as f:
        f.write(data)
    print("saved", os.path.relpath(DEST, ROOT))


if __name__ == "__main__":
    main()
