"""
Verified chunked downloader for large Zenodo archives.

Written after three separate integrity failures on this project, each of which
produced a file that `zipfile.ZipFile()` happily reported as VALID:

  1. a truncated download (connection dropped at ~200 MB);
  2. a `curl -C -` resume that duplicated a byte span;
  3. two concurrent shell fetchers appending to the same path, yielding 2.27 GB
     where 1.20 GB was expected.

`zipfile` only parses the trailing central directory, so none of these were
caught by opening the archive. Every one of them would have fed garbage bytes
into an external-validation analysis whose entire purpose is to be an
independent check.

This fetcher therefore: writes to a temporary path and only renames on success,
requests explicit byte ranges, verifies the length of every chunk, tracks the
offset itself rather than trusting the file size, asserts the exact final size,
and then CRC-verifies real archive members before declaring success.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
import zipfile

UA = {"User-Agent": "Mozilla/5.0 (compatible; research-pipeline/1.0)"}
CHUNK = 16 * 1024 * 1024


def content_length(url):
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url, start, end, timeout=300):
    h = dict(UA)
    h["Range"] = "bytes=%d-%d" % (start, end)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status not in (200, 206):
            raise IOError("unexpected status %s" % r.status)
        return r.read()


def download(url, out_path, expected=None, retries=6):
    tmp = out_path + ".part"
    total = expected or content_length(url)
    print("target %s (%d bytes)" % (out_path, total), flush=True)
    if os.path.exists(tmp):
        os.remove(tmp)

    off = 0
    t0 = time.time()
    with open(tmp, "wb") as fh:
        while off < total:
            end = min(off + CHUNK - 1, total - 1)
            want = end - off + 1
            data = None
            for attempt in range(retries):
                try:
                    data = fetch_range(url, off, end)
                    if len(data) == want:
                        break
                    data = None
                except Exception as exc:
                    if attempt == retries - 1:
                        print("chunk %d-%d failed: %s" % (off, end, exc), flush=True)
                time.sleep(2 + attempt)
            if data is None:
                print("FAILED at offset %d" % off, flush=True)
                return False
            fh.write(data)
            fh.flush()
            off += want
            # Track the offset ourselves; never infer progress from file size.
            if off % (128 * 1024 * 1024) < CHUNK or off == total:
                rate = off / max(1e-9, time.time() - t0) / 1e6
                print("  %3d%%  %d bytes  (%.1f MB/s)"
                      % (100 * off // total, off, rate), flush=True)

    actual = os.path.getsize(tmp)
    if actual != total:
        print("SIZE MISMATCH %d != %d" % (actual, total), flush=True)
        return False
    os.replace(tmp, out_path)
    print("size verified: %d bytes" % actual, flush=True)
    return True


def verify_zip(path, max_members=3):
    """CRC-verify real members - the central directory alone proves nothing."""
    try:
        z = zipfile.ZipFile(path)
        names = z.namelist()
        print("members: %d" % len(names), flush=True)
        picks = [n for n in names if not n.endswith("/")][:max_members]
        for n in picks:
            got = 0
            with z.open(n) as fh:            # raises BadZipFile / CRC error
                while True:
                    b = fh.read(1 << 20)
                    if not b:
                        break
                    got += len(b)
            print("  CRC OK  %-58s %8.2f MB" % (n[-58:], got / 1e6), flush=True)
        return True
    except Exception as exc:
        print("ARCHIVE INVALID: %s: %s" % (type(exc).__name__, exc), flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--expected", type=int, default=None)
    a = ap.parse_args()
    ok = download(a.url, a.out, a.expected)
    if ok:
        ok = verify_zip(a.out)
    print("FETCH_OK" if ok else "FETCH_FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
