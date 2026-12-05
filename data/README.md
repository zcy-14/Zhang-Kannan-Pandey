# Data

Raw data and features are git-ignored. Everything here is re-created by the
scripts below.

## Source

- File used: `traffic.pcapng.gz` (57 MB), from the Google Drive link set as
  `DATA_URL` in `src/download_data.py`. The file ID matches the link on the
  benchmark page.
- Benchmark page: https://nprint.github.io/benchmarks/application_identification/netml_vpn-nonvpn.html
- Paper that uses it: Holland et al., "New Directions in Automated Traffic
  Analysis", CCS '21 (arXiv 2008.02695), Table 1 and Section 5.4.1, "netML Non-VPN".
- Original data: ISCX VPN-nonVPN 2016, https://www.unb.ca/cic/datasets/vpn.html.
  The netML challenge released only flow features, so the nPrint authors
  recreated the raw packets with the netML authors' help. Their counts match the
  original "in the vast majority of cases", and the train/test split is not the
  original challenge's.
- License/terms: see "Still open" below. Download date: 2026-12-05.

## How to get and build the data

From the repo root, after `pip install -r requirements.txt`:

```bash
python -m src.download_data
python -m src.inspect_dataset data/raw/traffic.pcapng.gz     # Steps 1.2 and 1.3 report
python -m src.build_features data/raw/traffic.pcapng.gz      # about 20 s, writes 1.6 GB
python -m pytest tests/
```

Then `from src.data import load_data`; `X, y, groups = load_data("7")`.

## What the file contains (inspected 2026-12-05)

- 158,355 samples, 529,019 packets. Median 2 packets per sample, maximum 100;
  82% of samples have 2 or fewer packets and 2.8% have 10 or more.
- 97% of samples are UDP (first packet), 3% TCP.
- Each packet's pcapng comment is `sampleID,easylabel_mediumlabel_hardlabel`
  (the format given on the benchmark page), for example `p2p_torrent_torrent`:
  one string holding the easy, medium and hard labels.
- Timestamps store epoch seconds in the high word and microseconds in the low
  word (not a 64-bit tick count). `src/pcapng.py` reads them that way.
  Traffic spans 12 days, 2015-03-30 to 2015-06-05.

### Labels

| Granularity | Part of `easy_medium_hard` | Classes | Samples per class |
|---|---|---|---|
| 7 (easy) | first | 7 | 109 to 113,150 |
| 18 (medium) | second (the application) | 18 | 5 to 55,618 |
| 31 (hard) | third | 31 | 5 to 45,588 |

This follows the benchmark page's documented comment format (`labels_from_full`
in `src/data.py`). The 7-class set matches the netML challenge (audio, chat,
email, file transfer, tor, video, P2P). The 18-class set is by application (aim,
facebook, hangouts, skype, youtube, ...), so it merges across categories and
does not nest inside the 7 classes. That is by design, not a bug. The 31 third
parts map one-to-one onto the full label strings, so the partition is the same
either way.

### Session identifier (Step 1.3)

The file has **no session or capture identifier**. What exists:

- `start_time` (first packet) is saved in the manifest.
- Most classes come from very few capture bursts: with a gap of 10 minutes
  between samples, 28 of 31 classes have 3 or fewer bursts, and 19 of 31
  classes occur on a single day.
- `load_data(..., group_by="burst")` returns that burst proxy as `groups`
  (see `capture_bursts`). It is inferred from timestamps, not supplied, and
  must be described that way. The default is `groups=None`.

Consequence: a split by burst leaves many classes with one group, so they would
fall entirely in train or entirely in test. Step 2.2 requires recording those
classes rather than dropping them silently. The team still has to decide
whether to use this proxy, a stricter or looser gap, or to report that a
session-level split is not supported by the data.

## Features

Our own implementation of the nPrint bit layout (`src/features.py`): IPv4 (480
bits), TCP (480), UDP (64), optional payload bytes; -1 marks an absent header or
packet. This is not the official `nprint` binary; say so in the report.

Settings follow the paper's Table 1 for netML Non-VPN: IPv4+TCP+UDP headers and
10 packets per sample, no payload (published: 18 classes 66.2, 31 classes 60.9,
7 classes 76.1). The 7-class 81.9 adds 10 payload bytes per packet
(`PAYLOAD_BYTES = 10`). The paper's example commands use 5 packets, which
contradicts its table.

The paper removes IP addresses only; ports stay in. We drop both by default
(`drop_ip_port=True`, 1,280 columns), so keeping ports is the paper's setup and
a useful ablation. Full matrix: 158,355 x 10,240 int8 (1.6 GB); 8,960 columns
after dropping IP/port.

## Still open

1. Decide the session definition (above).
2. Decide packets per sample for modeling. With 10 packets most columns are
   padding; fewer packets or a subsample is much lighter on a laptop.
3. Dataset license: the benchmark site is Apache 2.0, but the data comes from
   UNB's ISCX VPN-nonVPN. Read their terms, and cite the netML paper (Barut et
   al., arXiv 2004.13006) and the nPrint paper (Holland et al., CCS '21).

The benchmark page lists "Disallowed Features: None", so dropping IPs and ports
is our choice (instructor guidance), not a benchmark rule. The published numbers
are nPrintML balanced accuracy; the paper's comparison column (67.3 / 42.1 /
34.9) is the netML leaderboard's balanced F1.
