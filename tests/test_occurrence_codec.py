"""An occurrence must round-trip as the exact JSON bytes used for receipts."""
import json
import struct
import zlib

import pytest

from agenticdd.contract import encoded


def codec():
    from agenticdd.core import occurrence_codec
    return occurrence_codec


def observation():
    design = {"matrix": [[1, -1], [-1, 1]]}
    return dict(raw=[[1.0, -1.0], [-1.0, 1.0]], raw_object=design.copy(),
                submitted=design.copy(), object=design, key="á", raw_key="á",
                witness={"object": "literal", "aliases": [True]}, score="2/3",
                raw_score="2/3", origin={"root": "r", "seed": 2**59 + 1})


@pytest.mark.parametrize("aliases", [True, False])
@pytest.mark.parametrize("level", [None, 1, 3])
@pytest.mark.parametrize("change", [
    {}, {"raw_object": None, "submitted": None, "raw_score": -1},
    {"raw_object": [0.0], "submitted": [0.0], "object": [-0.0]},
    {"raw_object": True, "submitted": 1.0, "object": 1, "raw_score": 1, "score": True},
    {"raw_key": None, "raw_object": {"a": 1}, "submitted": [], "object": {"b": 1}},
    {"raw_score": 2**100, "score": 2**100 + 1, "origin": None},
    {"object": {"points": [[1.1, 1.0000000000000002]]}, "submitted": {"points": [[1.1, 1]]}},
])
def test_exact_reconstruction(change, aliases, level):
    row = observation() | change
    before = encoded(row)
    data = codec().pack(row, aliases=aliases, level=level)
    assert codec().unpack(data) == before == encoded(row)


def test_absent_fields_do_not_become_null_and_names_cannot_collide():
    row = {"object": None, "submitted": None, "_aliases": 42, "field": {}, "key": "x"}
    assert codec().unpack(codec().pack(row)) == encoded(row)


def test_aliases_actually_save_space_and_reconstruction_is_independent():
    row = observation()
    data = codec().pack(row, aliases=True, level=None)
    assert data.count(b'"matrix"') == 1
    answer = json.loads(codec().unpack(data))
    answer["submitted"]["matrix"].clear()
    assert answer["object"] == answer["raw_object"] == row["object"]


def test_compression_skips_expansions():
    m = codec()
    for row in ({}, {"x": "a" * 10000}):
        raw = m.pack(row, aliases=False, level=None)
        packed = m.pack(row, aliases=False, level=1)
        if not row:
            assert packed == raw
        else:
            assert len(packed) < len(raw) / 10
        assert m.unpack(packed) == encoded(row)


@pytest.mark.parametrize("change", [
    lambda p: b"", lambda p: b"bad" + p[3:], lambda p: p[:-1],
    lambda p: p + b"bad", lambda p: p + zlib.compress(b"{}"),
    lambda p: p[:3] + b"\xff" + p[4:], lambda p: p[:4] + (2**32-1).to_bytes(4, 'big') + p[8:],
    lambda p: p[:8] + bytes([p[8] ^ 1]) + p[9:],
    lambda p: p[:-2] + bytes([p[-2] ^ 1]) + p[-1:],
])
def test_detect_damage_in_packet(change):
    m = codec()
    with pytest.raises(ValueError):
        m.unpack(change(m.pack(observation(), level=1)))


def test_small_length_cannot_expand_or_accept_an_incomplete_stream():
    m = codec()
    packet = m.pack({"x": "a" * 500_000}, level=1)
    with pytest.raises(ValueError):
        m.unpack(packet[:4] + struct.pack(">I", 32) + packet[8:])


def test_writer_and_reader_share_one_bound(monkeypatch):
    m = codec()
    packed = m.pack(observation())
    monkeypatch.setattr(m, "MAX_BYTES", 100)
    with pytest.raises(ValueError):
        m.unpack(packed)
    with pytest.raises(ValueError):
        m.pack(observation())


def test_non_finite_scores_are_never_stored():
    with pytest.raises(ValueError):
        codec().pack({"score": float("nan")})


def test_selected_format_uses_level_three_on_sign_records():
    row = observation() | {"raw": [[(i*j) % 13 for j in range(12)] for i in range(12)]}
    assert codec().pack(row) == codec().pack(row, aliases=False, level=3)


def test_bad_alias_length_is_rejected_before_expanding(monkeypatch):
    m = codec()
    body = encoded({"object": "x"*50000})
    packet = struct.pack(">3sBII", b"OC1", 4 | 8, len(body), 0) + body

    def detect_expansion(value):
        assert not isinstance(value, dict) or len(value) < 2
        return encoded(value)

    monkeypatch.setattr(m, "encoded", detect_expansion)
    with pytest.raises(ValueError):
        m.unpack(packet)


def test_concatenated_stream_inside_allowed_length():
    m = codec()
    packet = m.pack({"x":"a"*10000})
    with pytest.raises(ValueError, match="trailing"):
        m.unpack(packet + zlib.compress(b"{}"))


def test_fixed_huffman_candidate_reads_back_the_same_observation():
    row = observation()
    data = codec().pack(row, fixed=True)
    assert codec().unpack(data) == encoded(row)


@pytest.mark.parametrize("sealed", [False, True])
def test_candidates_are_independent_original_format_streams(sealed):
    from functools import partial
    row = dict(observation(), sealed=sealed, raw=[0.0, -0.0, True, 1, 1.0, 2**65] * 100)
    expected = encoded(row)
    for name in (1, 3, 6, 9):
        compress = partial(zlib.compress, level=name)
        packet = codec().pack(row, compressor=compress)
        codec().pack(dict(row, sealed=not sealed, object={"other":"unrelated"}), compressor=compress)
        assert codec().pack(row, compressor=compress) == packet, name
        magic, flags, n, checksum = struct.unpack(">3sBII", packet[:12])
        assert magic == b"OC1" and (flags & ~1) == 2 * sealed
        assert n == len(expected) and checksum == zlib.crc32(expected, flags)
        # A fresh stock decoder must not need history or a dictionary.
        assert (zlib.decompress(packet[12:]) if flags & 1 else packet[12:]) == expected
        assert codec().unpack(packet) == expected
        if sealed:
            with pytest.raises(ValueError, match="sealed"):
                codec().unpack(packet, public=True)
        for damaged in (packet[:-1], packet + b"\0", packet[:8] + bytes([packet[8] ^ 1]) + packet[9:]):
            with pytest.raises(ValueError):
                codec().unpack(damaged)


def test_compressor_observes_only_a_bounded_canonical_row(monkeypatch):
    m = codec()
    calls = []

    def oversized(raw):
        calls.append(raw)
        return b"x" * (len(raw) + 1)

    row = observation()
    assert m.pack(row, compressor=oversized) == m.pack(row, level=None)
    assert calls == [encoded(row)]
    monkeypatch.setattr(m, "MAX_BYTES", 3)
    with pytest.raises(ValueError):
        m.pack(row, compressor=oversized)
    assert len(calls) == 1


def test_reused_canonical_encoder_preserves_representation_and_rejects_cycles():
    m = codec()
    for change in (None, {}, [False, 1, 1., -0., 0, "ä"], {"z": "α", "a": [2**80]}, 3e-190):
        row = dict(observation(), proposal=change)
        assert m.canonical(row) == encoded(row)
    circular = []
    circular.append(circular)
    with pytest.raises(ValueError):
        m.canonical({"circular": circular})
    with pytest.raises(ValueError):
        m.canonical({"object": [float("inf")]})


def acquisition():
    obj = {"data": [[i, i * i] for i in range(10)]}
    return dict(observation(), raw=[1.0, -0.0], object=obj, submitted=obj.copy(), raw_object=obj.copy(),
                design_origin="optimizer", stage="acquire", repair_seed=54, repair_reason="unchanged",
                repair_changed=False, sealed=False, valid=True, raw_valid=True, recipe="fixture")


def test_active_writer_elides_repeated_fields_in_one_canonical_pass(monkeypatch):
    m = codec()
    row = acquisition()
    calls = []
    original = m.canonical

    def counted(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(m, "canonical", counted)
    packet = m.pack_active(row)
    assert calls == [row]
    assert packet[3] == 4 | 8 | 32
    assert m._restore(packet[12:], packet[3], len(encoded(row))) == encoded(row)
    # Avoid a parse and second serialization when reading the compact body.
    monkeypatch.setattr(m, "_restore", lambda *a: pytest.fail("unnecessary parse"))
    assert m.unpack(packet) == encoded(row)


@pytest.mark.parametrize("change", [
    {"object": {"data": [True]}, "submitted": {"data": [1]}, "raw_object": {"data": [1.0]}},
    {"raw_object": {"x": -0.0}, "object": {"x": 0.0}},
    {"key": "other"}, {"sealed": True}, {"extra": [1, 2]},
    {"origin": {"a": 1, "raw_key": 3, "submitted": "trick"}},
    {"witness": {"a": 1, "valid": False, "origin": None}},
    {"raw": [{"x": 1, "raw_score": 4}]}, {"raw": [0.0] * 1000},
    {"design_origin": {"x": 1, "key": "trick"}}, {"key": None, "raw_key": None},
    {k: {"a": 1, "origin": {"y": 2}} for k in ("object", "submitted", "raw_object")},
])
def test_active_packets_are_readable_by_the_original_reader(change):
    m = codec()
    row = acquisition() | change
    raw = encoded(row)
    packet = m.pack_active(row)
    magic, flags, size, crc = struct.unpack(">3sBII", packet[:12])
    assert magic == b"OC1" and size == len(raw) and crc == zlib.crc32(raw, flags)
    payload = zlib.decompress(packet[12:]) if flags & 1 else packet[12:]
    if flags & ~3:
        payload = m._restore(payload, flags, size)
    assert payload == m.unpack(packet) == raw
    if row["sealed"]:
        with pytest.raises(ValueError):
            m.unpack(packet, public=True)


def test_active_writer_limit_and_decode_integrity(monkeypatch):
    m = codec()
    row = acquisition()
    packet = m.pack_active(row)
    for broken in (packet[:-1], packet + b"!", packet[:4] + struct.pack(">I", 3) + packet[8:],
                   packet[:8] + bytes([packet[8] ^ 16]) + packet[9:]):
        with pytest.raises(ValueError):
            m.unpack(broken)
    monkeypatch.setattr(m, "MAX_BYTES", 13)
    with pytest.raises(ValueError):
        m.pack_active(row)


@pytest.mark.parametrize("raw", [[], [{"a": 0, "raw_score": 4}]])
def test_numeric_map_keys_remain_readable_in_the_original_format(raw):
    m = codec()
    row = acquisition() | {"witness": {2: "a", 10: "b"}, "raw": raw}
    packet = m.pack_active(row)
    _, flags, size, _ = struct.unpack(">3sBII", packet[:12])
    body = zlib.decompress(packet[12:]) if flags & 1 else packet[12:]
    if flags & ~3:
        body = m._restore(body, flags, size)
    assert body == encoded(row)
    assert m.unpack(packet) == encoded(row)


@pytest.mark.parametrize("prefix,suffix", [
    (b'{"wrapper":', b'}'), (b'[', b']'),
    (b'{"design_origin":', b'}'),
    (b'{"design_origin":"x","key":', b'}'),
])
def test_valid_checksum_cannot_make_nested_targets_into_public_aliases(prefix, suffix):
    body = prefix + b'{"a":1,"key":"k","object":[],"origin":{},"raw_score":0,"valid":true}' + suffix
    expanded = body.replace(b',"raw_score"', b',"raw_key":"k","raw_object":[],"raw_score"')
    expanded = expanded.replace(b',"valid"', b',"submitted":[],"valid"')
    packet = struct.pack(">3sBII", b"OC1", 44, len(expanded), zlib.crc32(expanded, 44)) + body
    with pytest.raises(ValueError):
        codec().unpack(packet, public=True)


@pytest.mark.parametrize("inner", [
    b'"origin":{"a":0,"raw_score":0,"valid":true}',
    b'"origin":{"a":"}","raw_score":0,"valid":true}',
    b'"origin":{},"raw":[{"x":0,"raw_score":0,"valid":true}]',
    b'"origin":{},"raw":[],"raw_score":0,"score":{"x":1,"valid":true}',
])
def test_alias_insertion_sites_must_both_be_top_level(inner):
    body = b'{"design_origin":"x","key":"k","object":{},' + inner + b'}'
    expanded = body.replace(b',"raw_score"', b',"raw_key":"k","raw_object":{},"raw_score"')
    expanded = expanded.replace(b',"valid"', b',"submitted":{},"valid"')
    packet = struct.pack(">3sBII", b"OC1", 44, len(expanded), zlib.crc32(expanded, 44)) + body
    with pytest.raises(ValueError):
        codec().unpack(packet, public=True)


class _SearchProbe(bytes):
    """Count complete multi-byte searches in Python without relying on a noisy timer."""
    def __init__(self, value):
        self.passes = []

    def find(self, token, *bounds):
        if len(token) > 1 and not bounds:
            self.passes.append(token)
        return super().find(token, *bounds)

    def __contains__(self, token):
        if isinstance(token, bytes) and len(token) > 1:
            self.passes.append(token)
        return super().__contains__(token)


@pytest.mark.parametrize("operation", ["remove", "restore"])
def test_plain_alias_body_avoids_separate_full_searches(operation):
    m = codec()
    row = acquisition() | {"key": "plain", "raw_key": "plain"}
    raw = encoded(row)
    body = encoded({k: v for k, v in row.items() if k not in ("raw_key", "raw_object", "submitted")})
    probe = _SearchProbe(raw if operation == "remove" else body)
    if operation == "remove":
        assert m._short_body(probe) == body
    else:
        assert m._expand_short(probe, len(raw)) == raw
    assert not probe.passes


@pytest.mark.parametrize("key", ["", "key", "quoted \"name\"", "\\ud", "𝄞", "á", "k" * 203])
def test_short_packet_matches_original_alias_bytes(key):
    m = codec()
    row = acquisition() | {"key": key, "raw_key": key}
    raw = encoded(row)
    compact = encoded({k: v for k, v in row.items() if k not in ("raw_key", "raw_object", "submitted")})
    packet = m.pack_active(row)
    if b"\\ud" not in compact:
        assert packet == struct.pack(">3sBII", b"OC1", 44, len(raw), zlib.crc32(raw, 44)) + compact
    else:
        assert packet[3] in (0, 1)
    assert m.unpack(packet, public=True) == raw


@pytest.mark.parametrize("field", ["raw_key", "raw_object", "submitted"])
@pytest.mark.parametrize("spelling", ["canonical", "spaces", "escaped"])
def test_conflicting_alias_cannot_pass_even_with_matching_crc(field, spelling):
    m = codec()
    row = acquisition()
    body = encoded({k: v for k, v in row.items()
                    if k == field or k not in ("raw_key", "raw_object", "submitted")})
    name = encoded(field)
    if spelling == "spaces":
        body = body.replace(name + b":", b" " + name + b" :")
    elif spelling == "escaped":
        escaped = b'"\\u00' + name[1:2].hex().encode() + name[2:]
        body = body.replace(name + b":", escaped + b":")
    obj = encoded(row["object"])
    pair = b',"raw_key":' + encoded(row["key"]) + b',"raw_object":' + obj
    wrong = body.replace(b',"raw_score":', pair + b',"raw_score":')
    wrong = wrong.replace(b',"valid":', b',"submitted":' + obj + b',"valid":')
    packet = struct.pack(">3sBII", b"OC1", 44, len(wrong), zlib.crc32(wrong, 44)) + body
    with pytest.raises(ValueError):
        m.unpack(packet, public=True)


@pytest.mark.parametrize("sealed", [False, True])
def test_earlier_nested_submission_preserves_original_alias_packet(sealed):
    row = acquisition() | {"raw": {"a": 0, "submitted": [1]}, "sealed": sealed}
    body = encoded({k: v for k, v in row.items() if k not in ("raw_key", "raw_object", "submitted")})
    raw = encoded(row)
    flags = 46 if sealed else 44
    packet = struct.pack(">3sBII", b"OC1", flags, len(raw), zlib.crc32(raw, flags)) + body
    assert codec().pack_active(row) == packet
    assert codec().unpack(packet) == raw


def test_nested_score_marker_keeps_the_original_general_reader():
    row = acquisition() | {"origin": {"a": 0, "raw_score": 7}}
    packet = codec().pack_active(row)
    assert packet[3] == 44
    assert codec()._expand_short(packet[12:], len(encoded(row))) is None
    assert codec().unpack(packet, public=True) == encoded(row)
