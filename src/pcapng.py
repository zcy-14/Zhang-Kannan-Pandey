"""Minimal pcapng reader for pcapML-labelled captures (no external dependencies).

pcapML stores each packet's label as an Enhanced Packet Block (EPB) comment
option, formatted ``sample_id,label[,more fields...]`` (see
https://github.com/nprint/pcapml). This module reads those blocks and groups
packets by sample id. It follows the pcapng spec, not the pcapml library, so
it can be tested without the dataset.
"""
import gzip
import struct
from collections import OrderedDict, namedtuple

Packet = namedtuple("Packet", "timestamp linktype data comment")   # timestamp in seconds

_SHB, _IDB, _EPB = 0x0A0D0D0A, 0x00000001, 0x00000006
_OPT_END, _OPT_COMMENT, _OPT_IF_TSRESOL = 0, 1, 9
_LITTLE_ENDIAN_MAGIC = b"\x4d\x3c\x2b\x1a"


def _pad4(n):
    return (n + 3) & ~3


def _options(options, e):
    """Yield (code, value bytes) from a pcapng options area. `e` is the endian prefix."""
    i = 0
    while i + 4 <= len(options):
        code, length = struct.unpack_from(e + "HH", options, i)
        if code == _OPT_END:
            return
        yield code, options[i + 4:i + 4 + length]
        i += 4 + _pad4(length)


def _comment(options, e):
    """First opt_comment string in an options area ('' if none)."""
    for code, value in _options(options, e):
        if code == _OPT_COMMENT:
            return value.decode("utf-8", "replace")
    return ""


def _ticks_per_second(options, e):
    """Timestamp resolution of an interface (if_tsresol); the default is microseconds."""
    for code, value in _options(options, e):
        if code == _OPT_IF_TSRESOL and value:
            v = value[0]
            return float(2 ** (v & 0x7F)) if v & 0x80 else 10.0 ** v
    return 1e6


def _seconds(ts_hi, ts_lo, ticks):
    """Packet time in seconds.

    The pcapng spec stores one 64-bit tick count split across ts_hi and ts_lo.
    The netML pcapML file instead stores epoch seconds in ts_hi and microseconds
    in ts_lo (libpcap style: ts_hi is about 1.43e9 and ts_lo < 1e6), which read
    as a 64-bit count gives dates thousands of years away. We detect that
    pattern (a plausible epoch second plus a sub-second field) and read it that way.
    """
    if 1e9 < ts_hi < 4e9 and ts_lo < 1_000_000:
        return ts_hi + ts_lo / 1e6
    return ((ts_hi << 32) | ts_lo) / ticks


def read_packets(path):
    """Yield a Packet for every Enhanced Packet Block in the pcapng file at `path`."""
    e = "<"
    interfaces = []   # interface id -> (link type, ticks per second); reset at each section header
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        while True:
            head = f.read(8)
            if len(head) < 8:
                return
            if struct.unpack("<I", head[:4])[0] == _SHB:
                magic = f.read(4)                      # byte-order magic
                e = "<" if magic == _LITTLE_ENDIAN_MAGIC else ">"
                total = struct.unpack(e + "I", head[4:8])[0]
                f.read(total - 12)
                interfaces = []
                continue
            btype, total = struct.unpack(e + "II", head)
            body = f.read(total - 8)
            if len(body) < total - 8:
                return
            body = body[:-4]                           # drop the trailing block length
            if btype == _IDB:
                linktype = struct.unpack_from(e + "H", body, 0)[0]
                interfaces.append((linktype, _ticks_per_second(body[8:], e)))
            elif btype == _EPB:
                iface, ts_hi, ts_lo, cap_len, _orig = struct.unpack_from(e + "IIIII", body, 0)
                data = body[20:20 + cap_len]
                options = body[20 + _pad4(cap_len):]
                linktype, ticks = interfaces[iface]
                yield Packet(_seconds(ts_hi, ts_lo, ticks), linktype, data, _comment(options, e))


def group_by_sample(path):
    """Return {sample_id: (fields, [Packet, ...])} in order of first appearance.

    `fields` is the list of comma-separated comment fields after the sample id
    (labels and any key=value metadata), taken from the sample's first packet.
    """
    samples = OrderedDict()
    for pkt in read_packets(path):
        sample_id, *fields = pkt.comment.split(",")
        if sample_id not in samples:
            samples[sample_id] = (fields, [])
        samples[sample_id][1].append(pkt)
    return samples
