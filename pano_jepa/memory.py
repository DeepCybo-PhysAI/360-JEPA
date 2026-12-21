"""Best-effort host memory checks for the large benchmark caches."""

import ctypes
import os
import sys


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def available_host_bytes():
    """Return the available physical host memory in bytes, or None if unknown."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="utf8") as stream:
                for line in stream:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        if os.name == "nt":
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
    except (OSError, ValueError, AttributeError):
        pass
    return None


def require_host_bytes(nbytes, purpose):
    """Raise a clear error if the host cannot hold a planned allocation."""
    available = available_host_bytes()
    if available is not None and available < nbytes:
        raise RuntimeError(
            f"{purpose} needs about {nbytes / 2**30:.1f} GiB of available host RAM, "
            f"but only {available / 2**30:.1f} GiB is available. See repbench/README.md."
        )
