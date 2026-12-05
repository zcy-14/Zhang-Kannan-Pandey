"""Download the netML VPN-nonVPN pcapML dataset into data/raw/.

Usage (from the repo root):
    python -m src.download_data --url "<Google Drive link from the benchmark page>"

The link is on https://nprint.github.io/benchmarks/application_identification/netml_vpn-nonvpn.html
Once it is confirmed to work, paste it into DATA_URL below so a clean checkout
needs no arguments. Files that already exist are not downloaded again.
"""
import argparse
import re
import sys

from src.config import DATA_DIR

RAW_DIR = DATA_DIR / "raw"
# Google Drive link supplied by Chengyue. TODO: confirm it matches the link on the benchmark page.
DATA_URL = "https://drive.google.com/file/d/1uEbrL9fl1kd5hDCziSjTEnzbtXUZYIdM/view"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default=DATA_URL, help="Google Drive share link or file id")
    args = parser.parse_args()
    if not args.url:
        sys.exit("No URL given. Pass --url, or set DATA_URL in src/download_data.py.")
    if RAW_DIR.exists() and any(RAW_DIR.iterdir()):
        print(f"{RAW_DIR} is not empty; skipping download. Delete it to download again.")
        return
    import gdown   # imported here so `import src.download_data` works without gdown installed
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # gdown >= 6 dropped `fuzzy=True`, so pull the file id out of the share link ourselves.
    match = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", args.url)
    file_id = (match.group(1) or match.group(2)) if match else args.url
    gdown.download(id=file_id, output=str(RAW_DIR) + "/")
    for path in sorted(RAW_DIR.iterdir()):
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
