"""Tests for Phase 1 (reader, nPrint bits, loader) on a small synthetic pcapML file.

Run from the repo root: pytest tests/
The synthetic capture follows the pcapng spec, so these tests check our code
against the format, not against the real dataset (see data/README.md).
"""
import struct
import warnings

import numpy as np
import pytest

from src import data, features
from src.pcapng import group_by_sample


def _block(btype, body):
    total = 12 + len(body)
    return struct.pack("<II", btype, total) + body + struct.pack("<I", total)


def _pad(b):
    return b + b"\x00" * (-len(b) % 4)


def _ipv4(proto, l4, src=(10, 0, 0, 1), dst=(93, 184, 216, 34)):
    header = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(l4), 1, 0x4000, 64, proto, 0,
                         bytes(src), bytes(dst))
    return header + l4


def _tcp(sport, dport):
    return struct.pack("!HHIIBBHHH", sport, dport, 1, 2, 5 << 4, 0x18, 1000, 0, 0) + b"data"


def _udp(sport, dport):
    return struct.pack("!HHHH", sport, dport, 12, 0) + b"data"


def _frame(ip):
    return b"\x00" * 12 + b"\x08\x00" + ip       # Ethernet II, ethertype IPv4


def _write_pcapng(path, samples, tsresol=None, ts=1, ts_hi=0):
    """samples: list of (comment, [ip packet bytes]). Writes one SHB, one IDB, then EPBs.
    tsresol: if_tsresol byte for the interface (None = spec default, microseconds)."""
    out = _block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
    idb_options = b"" if tsresol is None else struct.pack("<HHB3x", 9, 1, tsresol) + struct.pack("<HH", 0, 0)
    out += _block(1, struct.pack("<HHI", 1, 0, 65535) + idb_options)
    for comment, packets in samples:
        for ip in packets:
            frame = _frame(ip)
            comment_bytes = comment.encode()
            opts = struct.pack("<HH", 1, len(comment_bytes)) + _pad(comment_bytes)
            opts += struct.pack("<HH", 0, 0)
            body = struct.pack("<IIIII", 0, ts_hi, ts, len(frame), len(frame)) + _pad(frame) + opts
            out += _block(6, body)
    path.write_bytes(out)


@pytest.fixture
def capture(tmp_path):
    samples = [
        # real files carry "sample_id,category_app_subtype"; "cap=" is a made-up group field
        ("s1,video_youtube_youtube,cap=a", [_ipv4(6, _tcp(40000, 443))] * 3),
        ("s2,video_vimeo_vimeo,cap=a", [_ipv4(6, _tcp(40001, 443))] * 2),
        ("s3,audio_skype_skype-audio,cap=b", [_ipv4(17, _udp(5000, 3478))] * 4),
        ("s4,audio_skype_skype-audio,cap=c", [_ipv4(17, _udp(5001, 3478))]),
    ]
    path = tmp_path / "toy.pcapng"
    _write_pcapng(path, samples)
    return path


def test_reader_groups_packets_by_sample(capture):
    samples = group_by_sample(capture)
    assert list(samples) == ["s1", "s2", "s3", "s4"]
    assert samples["s1"][0] == ["video_youtube_youtube", "cap=a"]
    assert [len(p) for _, p in samples.values()] == [3, 2, 4, 1]


@pytest.mark.parametrize("tsresol, ticks, expected", [
    (None, 1_500_000, 1.5),          # default: microseconds
    (9, 1_500_000_000, 1.5),         # nanoseconds
    (3, 1_500, 1.5),                 # milliseconds
    (0x80 | 10, 1536, 1.5),          # 2**-10 s
])
def test_timestamps_use_interface_resolution(tmp_path, tsresol, ticks, expected):
    path = tmp_path / "ts.pcapng"
    _write_pcapng(path, [("s1,video_youtube_youtube", [_ipv4(6, _tcp(1, 2))])], tsresol, ticks)
    (sample,) = group_by_sample(path).values()
    assert sample[1][0].timestamp == pytest.approx(expected)


def test_seconds_plus_microseconds_timestamps(tmp_path):
    """The netML pcapML file stores epoch seconds in ts_hi and microseconds in ts_lo."""
    path = tmp_path / "ts.pcapng"
    _write_pcapng(path, [("s1,video_youtube_youtube", [_ipv4(6, _tcp(1, 2))])],
                  ts=517253, ts_hi=1427898557)
    (sample,) = group_by_sample(path).values()
    assert sample[1][0].timestamp == pytest.approx(1427898557.517253)


def test_reader_handles_gzip(capture, tmp_path):
    import gzip
    gz = tmp_path / "toy.pcapng.gz"
    gz.write_bytes(gzip.compress(capture.read_bytes()))
    assert list(group_by_sample(gz)) == ["s1", "s2", "s3", "s4"]


def test_header_widths_match_nprint():
    assert (features.IPV4_BITS, features.TCP_BITS, features.UDP_BITS) == (480, 480, 64)


def test_tcp_packet_bits(capture):
    pkt = group_by_sample(capture)["s1"][1][0]
    bits = features.packet_bits(pkt.data, pkt.linktype)
    cols = features.packet_columns()
    assert len(bits) == len(cols) == 1024
    ipv4_ver = [bits[i] for i, c in enumerate(cols) if c.startswith("ipv4_ver_")]
    assert ipv4_ver == [0, 1, 0, 0]                              # version 4
    tcp_sport = "".join(str(bits[i]) for i, c in enumerate(cols) if c.startswith("tcp_sport_"))
    assert int(tcp_sport, 2) == 40000
    assert (bits[features.IPV4_BITS + features.TCP_BITS:] == -1).all()   # no UDP header
    ipv4_opt = [bits[i] for i, c in enumerate(cols) if c.startswith("ipv4_opt_")]
    assert set(ipv4_opt) == {-1}                                 # no IP options: padded with -1


def test_missing_packets_are_padded(capture):
    packets = group_by_sample(capture)["s4"][1]
    vec = features.sample_bits(packets, n_packets=3)
    width = 1024
    assert len(vec) == 3 * width
    assert (vec[width:] == -1).all()


def test_ip_port_mask_selects_only_addresses_and_ports():
    cols = features.packet_columns()
    mask = features.ip_port_mask(cols)
    assert mask.sum() == 32 + 32 + 16 + 16 + 16 + 16
    kept = [c for c, m in zip(cols, mask) if not m]
    assert not any(("src" in c or "dst" in c or "sport" in c or "dport" in c) for c in kept)


def test_loader_end_to_end(capture, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "FEATURES_DIR", tmp_path / "features")
    data.build_features(capture, group_key="cap", n_packets=2)
    X, y, groups = data.load_data("31", group_by=None)
    assert X.shape[0] == len(y) == len(groups) == 4
    assert not X.isna().any().any()
    assert not any("ipv4_src" in c or "tcp_sport" in c or "udp_dport" in c for c in X.columns)
    assert list(groups) == ["a", "a", "b", "c"]
    X_full, _, _ = data.load_data("31", drop_ip_port=False)
    assert X_full.shape[1] > X.shape[1]
    assert set(data.load_data("7")[1]) == {"video", "audio"}
    assert set(data.load_data("18")[1]) == {"youtube", "vimeo", "skype"}
    # the 31 classes are named by the whole easy_medium_hard string (see labels_from_full)
    assert set(y) == {"video_youtube_youtube", "video_vimeo_vimeo", "audio_skype_skype-audio"}


def test_loader_without_group_key_returns_none(capture, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "FEATURES_DIR", tmp_path / "features")
    data.build_features(capture, n_packets=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, groups = data.load_data("7", group_by=None)
    assert groups is None and caught


def test_capture_bursts_split_on_time_gaps_and_labels():
    import pandas as pd
    manifest = pd.DataFrame({
        "label_31": ["a", "a", "a", "a", "b", "b"],
        "start_time": [0, 100, 5000, 5100, 0, 50],       # seconds
    })
    ids = data.capture_bursts(manifest, gap_seconds=600)
    assert ids[0] == ids[1] and ids[2] == ids[3] and ids[0] != ids[2]
    assert ids[4] == ids[5] and ids[4] not in {ids[0], ids[2]}


def test_loader_burst_groups(capture, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "FEATURES_DIR", tmp_path / "features")
    data.build_features(capture, n_packets=1)
    _, y, groups = data.load_data("31", group_by="burst")
    assert len(groups) == len(y) == 4
    assert data.load_data("31")[2].tolist() == groups.tolist()   # burst is the default
    with pytest.raises(ValueError):
        data.load_data("31", group_by="nonsense")


def test_loader_rejects_unknown_granularity():
    with pytest.raises(ValueError):
        data.load_data("5")
