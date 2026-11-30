"""Match Windows OpenCL GPU devices to hardware adapters identified by DXCore."""
import ctypes as ct
from dataclasses import dataclass
from uuid import UUID

Ptr = ct.c_void_p
UInt = ct.c_uint32


@dataclass(frozen=True)
class Candidate:
    handle: int
    name: str
    driver: str
    identity: str


def _method(obj, slot, result, *arguments):
    table = ct.cast(obj, ct.POINTER(ct.POINTER(Ptr))).contents
    return ct.WINFUNCTYPE(result, Ptr, *arguments)(table[slot])


def _discrete(luid):
    library = ct.WinDLL("dxcore.dll", winmode=0x800)
    create = library.DXCoreCreateAdapterFactory
    create.argtypes = [Ptr, ct.POINTER(Ptr)]
    create.restype = ct.c_long
    factory, adapter = Ptr(), Ptr()
    factory_id = UUID("78ee5945-c36e-4b13-a669-005dd11c0f06").bytes_le
    adapter_id = UUID("f0db4c7f-fe5a-42a2-bd62-f2a6cf6fc83e").bytes_le
    if create(factory_id, ct.byref(factory)) < 0:
        return False
    try:
        by_luid = _method(factory, 4, ct.c_long, Ptr, Ptr, Ptr)
        if by_luid(factory, luid, adapter_id, ct.byref(adapter)) < 0:
            return False
        get_property = _method(adapter, 6, ct.c_long, UInt, ct.c_size_t, Ptr)
        hardware, integrated = ct.c_bool(), ct.c_bool()
        return (get_property(adapter, 11, 1, ct.byref(hardware)) == 0 and hardware.value
                and get_property(adapter, 12, 1, ct.byref(integrated)) == 0 and not integrated.value)
    finally:
        for obj in (adapter, factory):
            if obj:
                _method(obj, 2, UInt)(obj)


def discrete_devices():
    library = ct.WinDLL("OpenCL.dll", winmode=0x800)
    platforms = library.clGetPlatformIDs
    platforms.argtypes = [UInt, Ptr, Ptr]
    devices = library.clGetDeviceIDs
    devices.argtypes = [Ptr, ct.c_uint64, UInt, Ptr, Ptr]
    info = library.clGetDeviceInfo
    info.argtypes = [Ptr, UInt, ct.c_size_t, Ptr, Ptr]

    def probe(handle, key):
        size = ct.c_size_t()
        if info(handle, key, 0, None, ct.byref(size)) or not 0 < size.value <= 4096:
            return b""
        buffer = ct.create_string_buffer(size.value)
        return b"" if info(handle, key, size, buffer, None) else buffer.raw

    count = UInt()
    if platforms(0, None, ct.byref(count)) or not count.value:
        return []
    entries = (Ptr * count.value)()
    if platforms(count, entries, None):
        return []
    candidates = []
    for platform in entries:
        if devices(platform, 4, 0, None, ct.byref(count)) or not count.value:
            continue
        handles = (Ptr * count.value)()
        if devices(platform, 4, count, handles, None):
            continue
        for handle in handles:
            # cl_khr_device_uuid provides the LUID shared by OpenCL and Windows.
            if int.from_bytes(probe(handle, 0x106C), "little") != 1:
                continue
            luid = probe(handle, 0x106D)
            if len(luid) != 8 or not _discrete(luid):
                continue
            name, driver = (probe(handle, key).rstrip(b"\0").decode("utf8", "replace")
                            for key in (0x102B, 0x102D))
            identity = probe(handle, 0x106A) or luid
            if name and driver:
                candidates.append(Candidate(handle, name, driver, identity.hex()))
    return candidates
