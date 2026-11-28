"""Scalar port of the Microsoft UCRT qsort element-exchange order.

Source Microsoft.Windows.SDK.CRTSource 10.0.22621.3,
c/Source/ucrt/stdlib/qsort.cpp, SHA256
a47d36674b4af45c68594217a726dfb79350a6d2f576aacaccd107232290ee76.
Copyright (c) Microsoft Corporation. MIT license; see
third_party_licenses/microsoft_ucrt.txt. This algorithm is required to preserve
observable equal-CRC subgroup order in the pinned Windows dcm2niix build; it is
not a performance optimization or a claim about other platforms' C libraries.
"""

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


def ucrt_sort(values: list[T], key: Callable[[T], Any]) -> None:
    """qsort/shortsort over element indices with the original comparisons."""
    if len(values) < 2:
        return
    lo, hi = 0, len(values) - 1
    stack: list[tuple[int, int]] = []

    def compare(left: int, right: int) -> int:
        a, b = key(values[left]), key(values[right])
        return -1 if a < b else 1 if a > b else 0

    def swap(left: int, right: int) -> None:
        if left != right:
            values[left], values[right] = values[right], values[left]

    while True:
        size = hi - lo + 1
        if size <= 8:
            while hi > lo:
                maximum = lo
                for position in range(lo + 1, hi + 1):
                    if compare(position, maximum) > 0:
                        maximum = position
                swap(maximum, hi)
                hi -= 1
        else:
            mid = lo + size // 2
            if compare(lo, mid) > 0:
                swap(lo, mid)
            if compare(lo, hi) > 0:
                swap(lo, hi)
            if compare(mid, hi) > 0:
                swap(mid, hi)
            low, high = lo, hi
            while True:
                if mid > low:
                    while True:
                        low += 1
                        if not (low < mid and compare(low, mid) <= 0):
                            break
                if mid <= low:
                    while True:
                        low += 1
                        if not (low <= hi and compare(low, mid) <= 0):
                            break
                while True:
                    high -= 1
                    if not (high > mid and compare(high, mid) > 0):
                        break
                if high < low:
                    break
                swap(low, high)
                if mid == high:
                    mid = low
            high += 1
            if mid < high:
                while True:
                    high -= 1
                    if not (high > mid and compare(high, mid) == 0):
                        break
            if mid >= high:
                while True:
                    high -= 1
                    if not (high > lo and compare(high, mid) == 0):
                        break
            if high - lo >= hi - low:
                if lo < high:
                    stack.append((lo, high))
                if low < hi:
                    lo = low
                    continue
            else:
                if low < hi:
                    stack.append((low, hi))
                if lo < high:
                    hi = high
                    continue
        if not stack:
            return
        lo, hi = stack.pop()
