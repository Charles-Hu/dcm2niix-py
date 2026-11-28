"""miniz 1.15 Huffman and DEFLATE block writer for writeNiiGz.

Ports tdefl_calculate_minimum_redundancy, tdefl_huffman_enforce_max_code_size,
tdefl_optimize_huffman_table, tdefl_start_dynamic_block, tdefl_compress_lz_codes
and tdefl_flush_block in console/miniz.c (Rich Geldreich, public domain).
Minimum-redundancy algorithm by Alistair Moffat and Jyrki Katajainen.
Upstream 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. See miniz-unlicense.txt.
"""

from bisect import bisect_right
from collections import Counter

Token = int | tuple[int, int]
LENGTH_BASE = (
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    15,
    17,
    19,
    23,
    27,
    31,
    35,
    43,
    51,
    59,
    67,
    83,
    99,
    115,
    131,
    163,
    195,
    227,
    258,
)
LENGTH_BITS = (
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    2,
    2,
    2,
    2,
    3,
    3,
    3,
    3,
    4,
    4,
    4,
    4,
    5,
    5,
    5,
    5,
    0,
)
DIST_BASE = (
    1,
    2,
    3,
    4,
    5,
    7,
    9,
    13,
    17,
    25,
    33,
    49,
    65,
    97,
    129,
    193,
    257,
    385,
    513,
    769,
    1025,
    1537,
    2049,
    3073,
    4097,
    6145,
    8193,
    12289,
    16385,
    24577,
)
DIST_BITS = (
    0,
    0,
    0,
    0,
    1,
    1,
    2,
    2,
    3,
    3,
    4,
    4,
    5,
    5,
    6,
    6,
    7,
    7,
    8,
    8,
    9,
    9,
    10,
    10,
    11,
    11,
    12,
    12,
    13,
    13,
)
SWIZZLE = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)


class BitWriter:
    def __init__(self):
        self.data = bytearray()
        self.pending = 0
        self.width = 0

    def put(self, value: int, width: int) -> None:
        self.pending |= value << self.width
        self.width += width
        while self.width >= 8:
            self.data.append(self.pending & 255)
            self.pending >>= 8
            self.width -= 8

    def align(self) -> None:
        if self.width:
            self.put(0, 8 - self.width)


def _minimum_redundancy(weights: list[int]) -> list[int]:
    """Replace sorted nonzero frequencies with code depths, preserving tied order."""
    n = len(weights)
    if n <= 1:
        return [1] * n
    weights[0] += weights[1]
    root, leaf = 0, 2
    for node in range(1, n - 1):
        if leaf >= n or weights[root] < weights[leaf]:
            weights[node], weights[root] = weights[root], node
            root += 1
        else:
            weights[node] = weights[leaf]
            leaf += 1
        if leaf >= n or (root < node and weights[root] < weights[leaf]):
            weights[node] += weights[root]
            weights[root] = node
            root += 1
        else:
            weights[node] += weights[leaf]
            leaf += 1
    weights[n - 2] = 0
    for i in range(n - 3, -1, -1):
        weights[i] = weights[weights[i]] + 1
    available, depth = 1, 0
    root, tail = n - 2, n - 1
    while available:
        used = 0
        while root >= 0 and weights[root] == depth:
            used += 1
            root -= 1
        for _ in range(available - used):
            weights[tail] = depth
            tail -= 1
        available = used * 2
        depth += 1
    return weights


def _lengths(counts: list[int], limit: int) -> list[int]:
    symbols = sorted((s for s, f in enumerate(counts) if f), key=counts.__getitem__)
    depths = _minimum_redundancy([counts[s] for s in symbols])
    histogram = Counter(min(limit, width) for width in depths)
    if len(symbols) > 1:
        total = sum(freq << (limit - width) for width, freq in histogram.items())
        while total > 1 << limit:
            histogram[limit] -= 1
            for width in range(limit - 1, 0, -1):
                if histogram[width]:
                    histogram[width] -= 1
                    histogram[width + 1] += 2
                    break
            total -= 1
    lengths = [0] * len(counts)
    for width in range(1, limit + 1):
        for _ in range(histogram[width]):
            lengths[symbols.pop()] = width
    return lengths


def _codes(lengths: list[int]) -> list[tuple[int, int]]:
    histogram = Counter(lengths)
    following = [0] * (max(lengths) + 1)
    for width in range(2, len(following)):
        following[width] = (following[width - 1] + histogram[width - 1]) << 1
    result = []
    for width in lengths:
        bits = 0
        if width:
            value = following[width]
            following[width] += 1
            for _ in range(width):
                bits = (bits << 1) | (value & 1)
                value >>= 1
        result.append((bits, width))
    return result


def _pack_lengths(lengths: list[int]) -> list[tuple[int, int]]:
    packed = []
    pos = 0
    while pos < len(lengths):
        width = lengths[pos]
        end = pos + 1
        while end < len(lengths) and lengths[end] == width:
            end += 1
        count = end - pos
        if width == 0:
            while count >= 11:
                emit = min(count, 138)
                packed.append((18, emit - 11))
                count -= emit
            if count >= 3:
                packed.append((17, count - 3))
                count = 0
        else:
            packed.append((width, 0))
            count -= 1
            while count >= 3:
                emit = min(count, 6)
                packed.append((16, emit - 3))
                count -= emit
        packed.extend([(width, 0)] * count)
        pos = end
    return packed


def _dynamic_header(writer: BitWriter, literals: list[int], distances: list[int]):
    ll, dl = _lengths(literals, 15), _lengths(distances, 15)
    nlit = max(257, max((i + 1 for i, n in enumerate(ll) if n), default=0))
    ndist = max(1, max((i + 1 for i, n in enumerate(dl) if n), default=0))
    packed = _pack_lengths(ll[:nlit] + dl[:ndist])
    counts = Counter(s for s, _ in packed)
    cl = _lengths([counts[i] for i in range(19)], 7)
    size = max(4, max(i + 1 for i, symbol in enumerate(SWIZZLE) if cl[symbol]))
    writer.put(2, 2)
    writer.put(nlit - 257, 5)
    writer.put(ndist - 1, 5)
    writer.put(size - 4, 4)
    for symbol in SWIZZLE[:size]:
        writer.put(cl[symbol], 3)
    codes = _codes(cl)
    for sym, extra in packed:
        writer.put(*codes[sym])
        if sym >= 16:
            writer.put(extra, (2, 3, 7)[sym - 16])
    return _codes(ll), _codes(dl)


def _huffman_block(writer: BitWriter, tokens: list[Token], *, fixed: bool) -> None:
    if fixed:
        writer.put(1, 2)
        lit_codes = _codes([8] * 144 + [9] * 112 + [7] * 24 + [8] * 8)
        dist_codes = _codes([5] * 32)
    else:
        literals, distances = [0] * 288, [0] * 32
        literals[256] = 1
        for token in tokens:
            if isinstance(token, int):
                literals[token] += 1
            else:
                length, distance = token
                literals[256 + bisect_right(LENGTH_BASE, length)] += 1
                distances[bisect_right(DIST_BASE, distance) - 1] += 1
        lit_codes, dist_codes = _dynamic_header(writer, literals, distances)
    for token in tokens:
        if isinstance(token, int):
            writer.put(*lit_codes[token])
        else:
            length, distance = token
            symbol = bisect_right(LENGTH_BASE, length) - 1
            writer.put(*lit_codes[257 + symbol])
            writer.put(length - LENGTH_BASE[symbol], LENGTH_BITS[symbol])
            symbol = bisect_right(DIST_BASE, distance) - 1
            writer.put(*dist_codes[symbol])
            writer.put(distance - DIST_BASE[symbol], DIST_BITS[symbol])
    writer.put(*lit_codes[256])


# tdefl_flush_block reserves 16 bytes of the miniz output buffer for bit stores.
_BLOCK_OUTPUT_END = (65536 * 13) // 10 - 16


def write_block(
    writer: BitWriter,
    tokens: list[Token],
    data: bytes,
    start: int,
    end: int,
    allow_stored: bool,
    final: bool,
) -> None:
    block_start = len(writer.data)
    writer.put(int(final), 1)
    saved = len(writer.data), writer.pending, writer.width
    size = end - start
    _huffman_block(writer, tokens, fixed=size < 48)
    # All conversion callers use deflateInit with a two-byte zlib header.
    # Containers strip or prepend it outside this raw bit writer.
    prefix = 2 if start == 0 else 0
    fits = prefix + len(writer.data) - block_start < _BLOCK_OUTPUT_END
    use_raw = size and allow_stored and len(writer.data) - saved[0] + 1 >= size
    if use_raw or not fits:
        length, writer.pending, writer.width = saved
        del writer.data[length:]
    if use_raw:
        writer.put(0, 2)
        writer.align()
        writer.put(size, 16)
        writer.put(size ^ 65535, 16)
        writer.data.extend(data[start:end])
    elif not fits:
        _huffman_block(writer, tokens, fixed=True)
    if final:
        writer.align()
