"""Build nPrint bit features from the downloaded pcapML capture.

Usage (from the repo root):
    python -m src.build_features data/raw/<file>.pcapng [--max-samples 500] [--group-key KEY]

Run with --max-samples 500 first to check shapes (Step 1.4), then without it.
Output goes to data/features/ (see src/data.py).
"""
import argparse
import time

from src import features
from src.data import build_features


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pcapng", help="path to the pcapML-labelled .pcapng file")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--group-key", default=None,
                        help="key=value comment field to use as the session group "
                             "(choose it with `python -m src.inspect_dataset` first)")
    parser.add_argument("--n-packets", type=int, default=features.N_PACKETS)
    parser.add_argument("--payload-bytes", type=int, default=features.PAYLOAD_BYTES)
    args = parser.parse_args()

    start = time.time()
    shape = build_features(args.pcapng, args.group_key, args.max_samples,
                           args.n_packets, args.payload_bytes)
    print(f"X shape {shape} (samples x features) in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
