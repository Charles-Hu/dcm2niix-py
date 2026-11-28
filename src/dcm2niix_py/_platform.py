"""Identify the native target of this Python process for build-specific behavior."""

import platform
import sys

MACOS_ARM64 = sys.platform == "darwin" and platform.machine() == "arm64"

LINUX_GLIBC_X86_64 = (
    sys.platform == "linux"
    and platform.machine() == "x86_64"
    and platform.libc_ver()[0] == "glibc"
)
# Identifies the upstream release's zlib level and failure semantics.
CLOUDFLARE_ZLIB = MACOS_ARM64 or LINUX_GLIBC_X86_64
