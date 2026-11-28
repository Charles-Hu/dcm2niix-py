"""Apple libc element-exchange order used by the native macOS reference.

The dcm2niix calls in console/nii_dicom_batch.cpp::nii_loadDirCore compare CRCs
and DICOM image keys, at upstream 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Ported from Apple's Libc-1669.60.4, commit 7e0553417ca202e46672bab3a6f20a841307526d,
stdlib/FreeBSD/qsort.c (med3, _isort, _qsort) and heapsort.c (CREATE, SELECT).
Copyright (c) 1991, 1992, 1993 The Regents of the University of California.
BSD-3-Clause. See third_party_licenses/apple_libc_sort.txt.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Any, TypeVar

from .._platform import MACOS_ARM64

T = TypeVar("T")
Record = tuple[Any, T]


def _qualified_libc() -> bool:
    if not MACOS_ARM64:
        return False
    # dyld reports the loaded image's LC_ID_DYLIB version (major.minor.patch).
    try:
        query = ctypes.CDLL(None).NSVersionOfRunTimeLibrary
    except (AttributeError, OSError):
        return False
    query.argtypes = [ctypes.c_char_p]
    query.restype = ctypes.c_int32
    return query(b"system_c") == (1669 << 16 | 60 << 8 | 4)


QUALIFIED_DARWIN_SORT = _qualified_libc()


def _heap_sort(records: list[Record], start: int, count: int) -> None:
    """Darwin heapsort uses the left child on ties and lifts an equal saved key."""
    # Heap indices in CREATE and SELECT start at one.
    base = start - 1
    for root in range(count // 2, 0, -1):
        parent = root
        while 2 * parent <= count:
            child = 2 * parent
            if child < count and records[base + child][0] < records[base + child + 1][0]:
                child += 1
            if records[base + child][0] <= records[base + parent][0]:
                break
            records[base + parent], records[base + child] = records[base + child], records[base + parent]
            parent = child

    while count > 1:
        saved = records[base + count]
        records[base + count] = records[start]
        count -= 1
        parent = 1
        while 2 * parent <= count:
            child = 2 * parent
            if child < count and records[base + child][0] < records[base + child + 1][0]:
                child += 1
            records[base + parent] = records[base + child]
            parent = child
        while parent > 1 and saved[0] >= records[base + parent // 2][0]:
            records[base + parent] = records[base + parent // 2]
            parent //= 2
        records[base + parent] = saved


def darwin_sort(values: list[T], key: Callable[[T], Any]) -> None:
    """Sort by the materialized upstream keys, without using an index tie breaker."""
    if len(values) < 2:
        return
    records = [(key(value), value) for value in values]

    def median(a: int, b: int, c: int) -> int:
        ka, kb, kc = records[a][0], records[b][0], records[c][0]
        if ka < kb:
            if kb < kc:
                return b
            return c if ka < kc else a
        if kb > kc:
            return b
        return a if ka < kc else c

    def insertion(start: int, end: int, swap_limit: int = 0) -> bool:
        swaps = 0
        for i in range(start + 1, end):
            while i > start and records[i - 1][0] > records[i][0]:
                records[i], records[i - 1] = records[i - 1], records[i]
                swaps += 1
                if swap_limit and swaps > swap_limit:
                    return False
                i -= 1
        return True

    def partition(start: int, end: int, depth: int) -> None:
        count = end - start
        if depth == 0:
            _heap_sort(records, start, count)
            return
        if count <= 7:
            insertion(start, end)
            return
        left, mid, right = start, start + count // 2, end - 1
        if count > 40:
            step = count // 8
            left = median(left, left + step, left + 2 * step)
            mid = median(mid - step, mid, mid + step)
            right = median(right - 2 * step, right - step, right)
        pivot = median(left, mid, right)
        records[start], records[pivot] = records[pivot], records[start]
        key_at_pivot = records[start][0]
        left_equal = low = start + 1
        right_equal = high = end - 1
        exchanged = False
        while True:
            while low <= high and records[low][0] <= key_at_pivot:
                if records[low][0] == key_at_pivot:
                    records[left_equal], records[low] = records[low], records[left_equal]
                    left_equal += 1
                    exchanged = True
                low += 1
            while low <= high and records[high][0] >= key_at_pivot:
                if records[high][0] == key_at_pivot:
                    records[high], records[right_equal] = records[right_equal], records[high]
                    right_equal -= 1
                    exchanged = True
                high -= 1
            if low > high:
                break
            records[low], records[high] = records[high], records[low]
            exchanged = True
            low += 1
            high -= 1

        block = min(left_equal - start, low - left_equal)
        for i in range(block):
            a, b = start + i, low - block + i
            records[a], records[b] = records[b], records[a]
        block = min(right_equal - high, end - right_equal - 1)
        for i in range(block):
            a, b = low + i, end - block + i
            records[a], records[b] = records[b], records[a]
        if not exchanged and insertion(start, end, 1 + count // 4):
            return

        left_size, right_size = low - left_equal, right_equal - high
        if left_size > 1:
            partition(start, start + left_size, depth - 1)
        if right_size > 1:
            partition(end - right_size, end, depth - 1)

    partition(0, len(records), 2 * (len(records).bit_length() - 1))
    values[:] = [value for _, value in records]
