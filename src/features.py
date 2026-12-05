"""nPrint-style bit features for IPv4, TCP and UDP headers (pure Python/numpy).

Each packet becomes a fixed-width vector of bits: IPv4 header (480 bits), TCP
header (480), UDP header (64) and optionally the first PAYLOAD_BYTES of payload
(8 bits per byte). A bit is 0 or 1 when the header is present and -1 when it is
absent (or the packet does not exist), as in nPrint. A sample is the first
N_PACKETS packets, concatenated and padded with -1.

This is our own implementation of the nPrint layout, not the official `nprint`
binary. The field order follows the RFCs; verify N_PACKETS and PAYLOAD_BYTES
against the paper's configuration (see data/README.md).

Columns are named ``p{packet}_{field}_{bit}`` so IP addresses and ports can be
dropped by name (they identify the server, not the application).
"""
import re

import numpy as np

# nPrint paper (Holland et al., CCS '21), Table 1, netML Non-VPN: IPv4+TCP+UDP headers, 10 packets
# per sample, for 18 and 31 classes (66.2 / 60.9) and for 7 classes without payload (76.1). The
# 7-class 81.9 adds 10 payload bytes per packet (PAYLOAD_BYTES = 10). The paper's example commands
# use 5 packets (-c 5), which contradicts its table; we follow the table.
N_PACKETS = 10
PAYLOAD_BYTES = 0

LINKTYPE_ETHERNET, LINKTYPE_RAW = 1, 101

# (field name, width in bits), in header order. Option areas are padded with -1.
IPV4_FIELDS = [("ipv4_ver", 4), ("ipv4_ihl", 4), ("ipv4_tos", 8), ("ipv4_len", 16),
               ("ipv4_id", 16), ("ipv4_flags", 3), ("ipv4_foff", 13), ("ipv4_ttl", 8),
               ("ipv4_proto", 8), ("ipv4_cksum", 16), ("ipv4_src", 32), ("ipv4_dst", 32),
               ("ipv4_opt", 320)]
TCP_FIELDS = [("tcp_sport", 16), ("tcp_dport", 16), ("tcp_seq", 32), ("tcp_ack", 32),
              ("tcp_doff", 4), ("tcp_flags", 12), ("tcp_win", 16), ("tcp_cksum", 16),
              ("tcp_urg", 16), ("tcp_opt", 320)]
UDP_FIELDS = [("udp_sport", 16), ("udp_dport", 16), ("udp_len", 16), ("udp_cksum", 16)]

# Fields that identify hosts or services. Dropped by default (a leak, not a feature).
IP_FIELDS = ("ipv4_src", "ipv4_dst")
PORT_FIELDS = ("tcp_sport", "tcp_dport", "udp_sport", "udp_dport")
IP_PORT_FIELDS = IP_FIELDS + PORT_FIELDS

IPV4_BITS = sum(w for _, w in IPV4_FIELDS)    # 480
TCP_BITS = sum(w for _, w in TCP_FIELDS)      # 480
UDP_BITS = sum(w for _, w in UDP_FIELDS)      # 64


def packet_columns(payload_bytes=PAYLOAD_BYTES):
    """Column names for one packet, in the order produced by packet_bits()."""
    cols = [f"{name}_{b}" for name, w in IPV4_FIELDS + TCP_FIELDS + UDP_FIELDS for b in range(w)]
    cols += [f"payload_{i}" for i in range(payload_bytes * 8)]
    return cols


def feature_columns(n_packets=N_PACKETS, payload_bytes=PAYLOAD_BYTES):
    """Column names for a whole sample: p0_..., p1_..., ..."""
    return [f"p{i}_{c}" for i in range(n_packets) for c in packet_columns(payload_bytes)]


def ip_port_mask(columns, fields=IP_PORT_FIELDS):
    """Boolean array, True for columns that are IP-address or port bits (or only `fields`)."""
    # The field name sits between an optional "p{i}_" prefix and the "_{bit}" suffix.
    pattern = re.compile(r"^(?:p\d+_)?(.+)_\d+$")
    return np.array([pattern.match(c).group(1) in fields for c in columns])


def _bits(raw, n_bits):
    """Bits of `raw` (bytes) as int8, padded with -1 (or truncated) to n_bits."""
    out = np.full(n_bits, -1, dtype=np.int8)
    have = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:n_bits]
    out[:len(have)] = have
    return out


def _ip_packet(data, linktype):
    """Return the IPv4 packet bytes, or None if the frame is not IPv4."""
    if linktype == LINKTYPE_ETHERNET:
        if len(data) < 14:
            return None
        ethertype = int.from_bytes(data[12:14], "big")
        offset = 14
        while ethertype in (0x8100, 0x88A8) and len(data) >= offset + 4:   # skip VLAN tags
            ethertype = int.from_bytes(data[offset + 2:offset + 4], "big")
            offset += 4
        data = data[offset:] if ethertype == 0x0800 else b""
    elif linktype != LINKTYPE_RAW:
        return None
    return data if len(data) >= 20 and data[0] >> 4 == 4 else None


def packet_bits(data, linktype, payload_bytes=PAYLOAD_BYTES):
    """nPrint bit vector (int8, values -1/0/1) for one captured frame."""
    n = IPV4_BITS + TCP_BITS + UDP_BITS + payload_bytes * 8
    out = np.full(n, -1, dtype=np.int8)
    ip = _ip_packet(data, linktype)
    if ip is None:
        return out
    ihl = (ip[0] & 0x0F) * 4
    out[:IPV4_BITS] = _bits(ip[:ihl], IPV4_BITS)
    proto, l4 = ip[9], ip[ihl:]
    payload = b""
    if proto == 6 and len(l4) >= 20:                      # TCP
        doff = (l4[12] >> 4) * 4
        out[IPV4_BITS:IPV4_BITS + TCP_BITS] = _bits(l4[:doff], TCP_BITS)
        payload = l4[doff:]
    elif proto == 17 and len(l4) >= 8:                    # UDP
        out[IPV4_BITS + TCP_BITS:IPV4_BITS + TCP_BITS + UDP_BITS] = _bits(l4[:8], UDP_BITS)
        payload = l4[8:]
    if payload_bytes:
        start = IPV4_BITS + TCP_BITS + UDP_BITS
        out[start:] = _bits(payload[:payload_bytes], payload_bytes * 8)
    return out


def sample_bits(packets, n_packets=N_PACKETS, payload_bytes=PAYLOAD_BYTES):
    """Concatenate the first n_packets packets of a sample (pad missing packets with -1)."""
    width = IPV4_BITS + TCP_BITS + UDP_BITS + payload_bytes * 8
    out = np.full(n_packets * width, -1, dtype=np.int8)
    for i, pkt in enumerate(packets[:n_packets]):
        out[i * width:(i + 1) * width] = packet_bits(pkt.data, pkt.linktype, payload_bytes)
    return out
