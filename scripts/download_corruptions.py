"""
Downloads CIFAR-10-C and CIFAR-100-C into data/, with resume support,
and verifies each file's MD5 checksum.
"""
import hashlib
import sys
from pathlib import Path
import urllib.request

DATA = Path("data")
DATA.mkdir(exist_ok=True)

FILES = [
    ("CIFAR-10-C.tar",
     "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1",
     "56bf5dcef84df0e2308c6dcbcbbd8499"),
    ("CIFAR-100-C.tar",
     "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1",
     "11f0ed0f1191edbf9fa23466ae6021d3"),
]

def download(name, url, dest):
    # Resume: send a Range header starting at the bytes we already have.
    have = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except Exception as e:
        print(f"  connection error: {e}\n  Re-run the script to resume.")
        sys.exit(1)
    total = have + int(resp.headers.get("Content-Length", 0))
    mode = "ab" if have and resp.status == 206 else "wb"
    if mode == "wb":
        have = 0
    done = have
    with open(dest, mode) as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            pct = done / total * 100 if total else 0
            print(f"\r  {name}: {done/1e9:.2f} / {total/1e9:.2f} GB ({pct:4.1f}%)", end="")
    print()

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

for name, url, expected in FILES:
    dest = DATA / name
    print(f"Downloading {name} ...")
    download(name, url, dest)
    print(f"  verifying checksum ...")
    actual = md5(dest)
    if actual == expected:
        print(f"  OK  {actual}")
    else:
        print(f"  CHECKSUM MISMATCH (got {actual}, expected {expected}) -> file is damaged.")
        print(f"  Delete it with:  Remove-Item data\\{name}   then re-run this script.")
        sys.exit(1)

print("\nBoth archives downloaded and verified.")