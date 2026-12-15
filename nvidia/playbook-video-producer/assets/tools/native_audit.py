"""Inspect Windows PE/CHPE code maps and live process modules without executing them.

ARM64EC images often carry an AMD64 machine header. The CHPE code map, rather
than that header alone, identifies native and emulated code ranges. Unknown or
mixed code fails the strict gate; this does not prove which branches executed.
Layout: llvm/include/llvm/Object/COFF.h (chpe_metadata/chpe_range_entry).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
from pathlib import Path
import struct
import sys


def inspect_pe(path):
    result = {"path": str(path), "native": False}
    try:
        with open(path, "rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data[:2] != b"MZ":
                raise ValueError("not a PE image")
            pe = struct.unpack_from("<I", data, 60)[0]
            if data[pe:pe + 4] != b"PE\0\0":
                raise ValueError("invalid PE signature")
            machine, count = struct.unpack_from("<HH", data, pe + 4)
            optional = pe + 24
            optional_size = struct.unpack_from("<H", data, pe + 20)[0]
            magic = struct.unpack_from("<H", data, optional)[0]
            if magic not in (0x10B, 0x20B) or not count or optional + optional_size + count * 40 > len(data):
                raise ValueError("invalid optional header or section table")
            if machine in (0xAA64, 0x8664, 0xA641, 0xA64E) and magic != 0x20B:
                raise ValueError("64-bit machine requires a PE32+ header")
            result["machine"] = f"0x{machine:04X}"
            result["architecture"] = {0xAA64: "ARM64", 0xA641: "ARM64EC", 0xA64E: "ARM64X",
                                      0x8664: "AMD64", 0x14C: "x86"}.get(machine, "unknown")

            def offset(rva):
                for i in range(count):
                    section = optional + optional_size + i * 40
                    virtual_size, address, raw_size, raw = struct.unpack_from("<IIII", data, section + 8)
                    if address <= rva < address + max(virtual_size, raw_size):
                        location = raw + rva - address
                        if location >= len(data):
                            break
                        return location
                raise ValueError(f"unmapped RVA {rva:#x}")

            chpe = 0
            if magic == 0x20B and optional_size >= 200:
                base = struct.unpack_from("<Q", data, optional + 24)[0]
                directories = struct.unpack_from("<I", data, optional + 108)[0]
                if directories > 10:
                    rva, size = struct.unpack_from("<II", data, optional + 112 + 80)
                    if rva and size >= 208:
                        config = offset(rva)
                        if struct.unpack_from("<I", data, config)[0] >= 208:
                            chpe = struct.unpack_from("<Q", data, config + 200)[0]
            result["chpe"] = bool(chpe)
            if chpe:
                version, code_map, entries = struct.unpack_from("<III", data, offset(chpe - base))
                if version not in (1, 2) or not 0 < entries < 1_000_000:
                    raise ValueError("unsupported or empty CHPE code map")
                totals = {"ARM64": 0, "ARM64EC": 0, "AMD64": 0, "unknown": 0}
                ranges = offset(code_map)
                for i in range(entries):
                    start, length = struct.unpack_from("<II", data, ranges + i * 8)
                    totals[("ARM64", "ARM64EC", "AMD64", "unknown")[start & 3]] += length
                result["code_bytes"] = totals
                result["architecture"] = "ARM64EC/ARM64X"
                result["native"] = bool(totals["ARM64"] + totals["ARM64EC"]) and not (
                    totals["AMD64"] or totals["unknown"])
            else:
                result["native"] = machine == 0xAA64
    except (OSError, ValueError, struct.error, OverflowError) as exc:
        result["error"] = str(exc)
    return result


def process_modules(pid):
    """Read all loaded module paths using the native Windows process APIs."""
    from ctypes import wintypes as wt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    psapi.EnumProcessModulesEx.argtypes = [wt.HANDLE, ctypes.POINTER(wt.HMODULE), wt.DWORD,
                                          ctypes.POINTER(wt.DWORD), wt.DWORD]
    psapi.GetModuleFileNameExW.argtypes = [wt.HANDLE, wt.HMODULE, wt.LPWSTR, wt.DWORD]
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        capacity = 4096
        modules = (wt.HMODULE * capacity)()
        needed = wt.DWORD()
        if not psapi.EnumProcessModulesEx(handle, modules, ctypes.sizeof(modules), ctypes.byref(needed), 3):
            raise ctypes.WinError(ctypes.get_last_error())
        if needed.value > ctypes.sizeof(modules):
            raise RuntimeError("module list exceeds audit capacity")
        paths = []
        for module in modules[:needed.value // ctypes.sizeof(wt.HMODULE)]:
            path = ctypes.create_unicode_buffer(32768)
            if not psapi.GetModuleFileNameExW(handle, module, path, len(path)):
                raise ctypes.WinError(ctypes.get_last_error())
            paths.append(path.value)
        return sorted(set(paths), key=str.lower)
    finally:
        kernel.CloseHandle(handle)


def process_identity(pid):
    """Combine the live OS host/emulation view with the actual executable image."""
    from ctypes import wintypes as wt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    kernel.IsWow64Process2.argtypes = [wt.HANDLE, ctypes.POINTER(wt.USHORT), ctypes.POINTER(wt.USHORT)]
    kernel.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        machine, host = wt.USHORT(), wt.USHORT()
        path, size = ctypes.create_unicode_buffer(32768), wt.DWORD(32768)
        if not kernel.IsWow64Process2(handle, ctypes.byref(machine), ctypes.byref(host)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"pid": pid, "wow64_machine": f"0x{machine.value:04X}",
                "host_machine": f"0x{host.value:04X}", "executable": inspect_pe(path.value)}
    finally:
        kernel.CloseHandle(handle)


def native_process_view(identity, images):
    """ARM64 processes load the native view of ARM64X DLLs, including Windows DLLs.

    IsWow64Process2 alone also says 'not WOW64' for ARM64EC. Require a pure ARM64
    executable and check every module, so an EC/x64 process cannot pass this path.
    https://learn.microsoft.com/windows/arm/arm64ec#interoperability
    """
    exe = identity["executable"]
    pure = (identity["wow64_machine"] == "0x0000" and identity["host_machine"] == "0xAA64"
            and exe.get("machine") == "0xAA64" and exe.get("native") and not exe.get("chpe"))
    def arm_view(image):
        return (not image.get("error") and image.get("machine") == "0xAA64" and
                (image.get("native") or (image.get("code_bytes", {}).get("ARM64", 0) > 0
                 and not image.get("code_bytes", {}).get("unknown"))))
    return bool(pure and images and all(arm_view(image) for image in images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--pid", type=int, action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = list(args.paths)
    errors = []
    processes = []
    for pid in args.pid:
        try:
            identity = process_identity(pid)
            modules = process_modules(pid)
            identity["modules"] = modules
            identity["native_arm64_view"] = native_process_view(identity, [inspect_pe(p) for p in modules])
            processes.append(identity)
            paths.extend(modules)
        except (OSError, RuntimeError) as exc:
            errors.append({"pid": pid, "error": str(exc)})
    images = [inspect_pe(p) for p in sorted(set(paths))]
    passed = (bool(images) and not errors and all(inspect_pe(p)["native"] for p in args.paths)
              and all(p["native_arm64_view"] for p in processes))
    report = {"passed": passed, "static_images_all_native": all(p["native"] for p in images),
              "images": images, "processes": processes, "errors": errors,
              "limitation": "Loaded-module snapshot; repeat during inference, decoding and rendering. "
                            "Pure ARM64 processes use the ARM64 view of ARM64X DLLs. "
                            "Hybrid processes remain unverified; this is not instruction tracing."}
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
