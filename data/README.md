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
- License/terms: citation required, see "Still open" below. Download date: 2026-12-05.

## How to get and build the data

From the repo root, after `pip install -r requirements.txt`:

```bash
python -m src.download_data
python -m src.inspect_dataset data/raw/traffic.pcapng.gz     # Steps 1.2 and 1.3 report
python -m src.build_features data/raw/traffic.pcapng.gz      # about 20 s, writes 1.6 GB
python -m src.splits                                         # about 15 s, writes splits/*.npz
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

| Granularity | Class name taken from `easy_medium_hard` | Classes | Samples per class |
|---|---|---|---|
| 7 (easy) | first part | 7 | 109 to 113,150 |
| 18 (medium) | second part (the application) | 18 | 5 to 55,618 |
| 31 (hard) | the whole string | 31 | 5 to 45,588 |

This follows the benchmark page's documented comment format (`labels_from_full`
in `src/data.py`). The 7-class set matches the netML challenge (audio, chat,
email, file transfer, tor, video, P2P). The 18-class set is by application (aim,
facebook, hangouts, skype, youtube, ...), so it merges across categories and
does not nest inside the 7 classes. That is by design, not a bug. The benchmark's
"hard" label is the third part, which maps one-to-one onto the whole string, so the
31 classes are the same either way. We name them by the whole string (for example
`p2p_torrent_torrent`) because every saved prediction, split and table in this repo
uses those names, and the random split depends on them: stratified sampling on the
third part alone gives a different 25% test set.

### Session identifier (Step 1.3)

The file has **no session or capture identifier**, so `groups` is a proxy.
**Decision (2026-12-05, see PROJECT_CONTEXT.md §9): the burst proxy.**

- A *burst* is a run of same-31-class-label samples with no gap longer than
  10 minutes between consecutive `start_time`s (`capture_bursts` in
  `src/data.py`). It is inferred from timestamps, not supplied, and must be
  described that way in the report. It is the default:
  `load_data(granularity)` returns it as `groups`; `group_by=None` gives the
  manifest's own group column (none in this dataset, so `None`).
- Groups never span labels, so the 7- and 18-class group counts follow from the
  31-class table below.

Groups (bursts) per 31-class label, computed from the full dataset (158,355
samples; 5 s to build):

| 31-class label | Samples | Bursts | Largest burst (% of samples) |
|---|---:|---:|---:|
| `file-transfer_scp_scp-up` | 84 | 1 | 100% |
| `tor_facebook_tor-facebook` | 5 | 1 | 100% |
| `file-transfer_ftps_ftps-up` | 144 | 1 | 100% |
| `file-transfer_ftps_ftps-down` | 606 | 1 | 100% |
| `tor_google_tor-google` | 5 | 1 | 100% |
| `chat_skype_skype-chat` | 2,938 | 1 | 100% |
| `tor_twitter_tor-twitter` | 6 | 1 | 100% |
| `video_vimeo_vimeo` | 410 | 1 | 100% |
| `chat_hangouts_hangouts-chat` | 338 | 1 | 100% |
| `video_netflix_netflix` | 255 | 1 | 100% |
| `audio_spotify_spotify` | 204 | 1 | 100% |
| `video_skype_skype-video` | 543 | 1 | 100% |
| `video_vimeo_tor-vimeo` | 12 | 1 | 100% |
| `tor_youtube_tor-youtube` | 93 | 1 | 100% |
| `p2p_torrent_torrent` | 1,045 | 1 | 100% |
| `video_facebook_facebook-video` | 402 | 2 | 57% |
| `video_hangouts_hangouts-video` | 1,507 | 2 | 96% |
| `video_youtube_youtube` | 840 | 2 | 82% |
| `file-transfer_scp_scp-down` | 86 | 2 | 56% |
| `email_email_email` | 2,898 | 2 | 84% |
| `audio_voipbuster_voipbuster` | 2,773 | 2 | 64% |
| `audio_skype_skype-audio` | 21,131 | 2 | 98% |
| `file-transfer_skype_skype-file` | 31,006 | 3 | 99% |
| `file-transfer_sftp_sftp-down` | 79 | 3 | 42% |
| `chat_icq_icq-chat` | 434 | 3 | 83% |
| `chat_gmail_gmail-chat` | 446 | 3 | 55% |
| `chat_aim_aim-chat` | 409 | 3 | 88% |
| `audio_facebook_facebook-audio` | 43,454 | 3 | 99% |
| `chat_facebook_facebook-chat` | 505 | 4 | 74% |
| `audio_hangouts_hangouts-audio` | 45,588 | 4 | 96% |
| `file-transfer_sftp_sftp-up` | 109 | 4 | 29% |

Summary: 15 of 31 classes have a **single** burst, 28 have 3 or fewer, and none
has more than 4. A single-burst class cannot appear in both train and test of a
group split, so it lands entirely on one side. The 7-class label `p2p` has one
burst (all of it is `torrent`), and several 18-class labels (netflix, twitter,
google, torrent, spotify) have one. Step 2.2 must record these classes rather
than drop them silently, and the report should present the session-split gap
as a lower bound on leakage, since one burst can hold several true sessions.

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

1. Dataset license: UNB's dataset index says its datasets may be redistributed,
   republished and mirrored in any form if any use or redistribution cites the
   dataset and its paper (Draper-Gil et al., ICISSP 2016). It names no specific
   license, and we did not read the licensing note on the VPN-nonVPN download page,
   so a teammate should check it. We do not commit the data (git-ignored) and cite
   Draper-Gil et al., the netML paper (Barut et al., arXiv 2004.13006) and the nPrint
   paper (Holland et al., CCS '21). The benchmark site is Apache 2.0.

Decided: session definition = burst proxy (above); packets per sample = 10, as
in the paper's Table 1 (see PROJECT_CONTEXT.md §9). With 10 packets most columns
are padding, so subsample if a model is too slow on a laptop.

The benchmark page lists "Disallowed Features: None", so dropping IPs and ports
is our choice (instructor guidance), not a benchmark rule. The published numbers
are nPrintML balanced accuracy; the paper's comparison column (67.3 / 42.1 /
34.9) is the netML leaderboard's balanced F1.
