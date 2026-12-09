"""NVIDIA-only experimental importer: DX12 NT shared handles -> CUDA/Torch.

This is not a product default and is not attachment-resident zero-copy.
Native Host GPU-blits an Atom attachment into a shareable DX12 buffer and
exports NT handles; this module imports them with nvcuda.dll. A.11 is not closed.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32 = 2
CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE = 5
CU_EXTERNAL_MEMORY_DEDICATED = 0x1
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32 = 2
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE = 4
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32 = 10
CUDA_SUCCESS = 0


class CUDA_EXTERNAL_MEMORY_HANDLE_DESC(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint),
        ("_pad", ctypes.c_uint),
        ("win32_handle", ctypes.c_void_p),
        ("win32_name", ctypes.c_void_p),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class CUDA_EXTERNAL_MEMORY_BUFFER_DESC(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint),
        ("_pad", ctypes.c_uint),
        ("win32_handle", ctypes.c_void_p),
        ("win32_name", ctypes.c_void_p),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _WaitFence(ctypes.Structure):
    _fields_ = [("value", ctypes.c_ulonglong)]


class _WaitNvSciSync(ctypes.Union):
    _fields_ = [("fence", ctypes.c_void_p), ("reserved", ctypes.c_ulonglong)]


class _WaitKeyedMutex(ctypes.Structure):
    _fields_ = [("key", ctypes.c_ulonglong), ("timeoutMs", ctypes.c_uint)]


class _WaitParams(ctypes.Structure):
    _fields_ = [
        ("fence", _WaitFence),
        ("nvSciSync", _WaitNvSciSync),
        ("keyedMutex", _WaitKeyedMutex),
        ("reserved", ctypes.c_uint * 10),
    ]


class CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS(ctypes.Structure):
    """Official CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS layout (144 bytes)."""

    _fields_ = [
        ("params", _WaitParams),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class CudaDriverError(RuntimeError):
    pass

def itemsize_for_format(format_name: str) -> int:
    name = str(format_name or "")
    if "R8G8B8A8" in name:
        return 1
    if "R16G16B16A16" in name:
        return 2
    if "R16G16_FLOAT" in name or name.endswith("R16G16FLOAT") or "R16G16FLOAT" in name.replace("_", ""):
        return 2
    if "R10G10B10A2" in name:
        return 4
    if name in {"R32_FLOAT", "D32_FLOAT", "R32_UINT", "R32_SINT"} or "R32_" in name:
        return 4
    raise CudaDriverError(f"unsupported export format: {format_name!r}")


def typestr_for_format(format_name: str) -> str:
    name = str(format_name or "")
    if "R8G8B8A8" in name:
        return "|u1"
    if "R16G16B16A16" in name:
        return "<f2"
    if "R16G16_FLOAT" in name or "R16G16FLOAT" in name.replace("_", ""):
        return "<f2"
    if "R10G10B10A2" in name:
        return "<u4"
    if name in {"R32_UINT"}:
        return "<u4"
    if name in {"R32_FLOAT", "D32_FLOAT"} or "R32_FLOAT" in name:
        return "<f4"
    raise CudaDriverError(f"unsupported export format for torch wrap: {format_name!r}")



def _load_nvcuda() -> ctypes.WinDLL:
    try:
        return ctypes.WinDLL("nvcuda.dll")
    except OSError as exc:
        raise CudaDriverError(f"failed to load nvcuda.dll: {exc}") from exc


def _bind(dll: ctypes.WinDLL) -> None:
    def fn(name: str, restype, *argtypes):
        func = getattr(dll, name)
        func.restype = restype
        func.argtypes = list(argtypes)
        return func

    dll.cuInit = fn("cuInit", ctypes.c_int, ctypes.c_uint)
    dll.cuGetErrorName = fn("cuGetErrorName", ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))
    dll.cuCtxGetCurrent = fn("cuCtxGetCurrent", ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))
    dll.cuImportExternalMemory = fn(
        "cuImportExternalMemory",
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(CUDA_EXTERNAL_MEMORY_HANDLE_DESC),
    )
    dll.cuExternalMemoryGetMappedBuffer = fn(
        "cuExternalMemoryGetMappedBuffer",
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_void_p,
        ctypes.POINTER(CUDA_EXTERNAL_MEMORY_BUFFER_DESC),
    )
    dll.cuDestroyExternalMemory = fn("cuDestroyExternalMemory", ctypes.c_int, ctypes.c_void_p)
    dll.cuImportExternalSemaphore = fn(
        "cuImportExternalSemaphore",
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC),
    )
    dll.cuDestroyExternalSemaphore = fn("cuDestroyExternalSemaphore", ctypes.c_int, ctypes.c_void_p)
    dll.cuWaitExternalSemaphoresAsync = fn(
        "cuWaitExternalSemaphoresAsync",
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS),
        ctypes.c_uint,
        ctypes.c_void_p,
    )


def _check(dll: ctypes.WinDLL, err: int, what: str) -> None:
    if err == CUDA_SUCCESS:
        return
    name = ctypes.c_char_p()
    if dll.cuGetErrorName(err, ctypes.byref(name)) == 0 and name.value:
        label = name.value.decode("ascii", "replace")
    else:
        label = f"CUDA_ERROR_{err}"
    raise CudaDriverError(f"{what} failed: {label} ({err})")


def _ensure_torch_cuda_context() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise CudaDriverError("torch is not available in the existing venv") from exc
    if not torch.cuda.is_available():
        raise CudaDriverError("torch.cuda.is_available() is False")
    torch.cuda.init()
    torch.empty(0, device="cuda:0")
    return torch


@dataclass
class ImportedCudaBuffer:
    device_ptr: int
    byte_count: int
    width: int
    height: int
    channels: int
    bytes_per_row: int
    itemsize: int
    dtype_name: str
    _ext_mem: Any = None
    _ext_sem: Any = None
    _dll: Any = None
    _closed: bool = False

    def close(self) -> None:
        if self._closed:
            return
        dll = self._dll
        if dll is not None and self._ext_sem:
            dll.cuDestroyExternalSemaphore(self._ext_sem)
            self._ext_sem = None
        if dll is not None and self._ext_mem:
            dll.cuDestroyExternalMemory(self._ext_mem)
            self._ext_mem = None
        self._closed = True

    def __enter__(self) -> "ImportedCudaBuffer":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def as_torch_tensor(self) -> Any:
        torch = _ensure_torch_cuda_context()
        typestr = typestr_for_format(self.dtype_name)

        owner = self
        shape = (owner.height, owner.width, owner.channels) if owner.channels > 1 else (owner.height, owner.width)
        if owner.channels > 1:
            strides = (owner.bytes_per_row, owner.itemsize * owner.channels, owner.itemsize)
        else:
            strides = (owner.bytes_per_row, owner.itemsize)

        class _CudaArray:
            def __init__(self) -> None:
                self.__cuda_array_interface__ = {
                    "shape": shape,
                    "typestr": typestr,
                    "data": (owner.device_ptr, False),
                    "version": 3,
                    "strides": strides,
                    "stream": None,
                }

        tensor = torch.as_tensor(_CudaArray(), device="cuda:0")
        return tensor.contiguous().clone()


def import_shared_export(info: dict[str, Any]) -> ImportedCudaBuffer:
    _ensure_torch_cuda_context()

    resource_handle = int(info["resource_handle"])
    fence_handle = int(info["fence_handle"])
    fence_value = int(info["fence_value"])
    byte_count = int(info["byte_count"])
    if resource_handle == 0 or fence_handle == 0 or byte_count <= 0:
        raise CudaDriverError("shared export handles or byte_count are invalid")

    dll = _load_nvcuda()
    _bind(dll)
    _check(dll, dll.cuInit(0), "cuInit")
    current = ctypes.c_void_p()
    _check(dll, dll.cuCtxGetCurrent(ctypes.byref(current)), "cuCtxGetCurrent")
    if not current.value:
        raise CudaDriverError("no current CUDA context after torch.cuda.init(); refuse to create a second context")

    memory_handle_type = str(info.get("memory_handle_type") or "")
    api_name = str(info.get("api_name") or "")
    is_vulkan = memory_handle_type == "opaque_win32" or api_name == "vulkan"
    mem_desc = CUDA_EXTERNAL_MEMORY_HANDLE_DESC()
    mem_desc.type = (
        CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32
        if is_vulkan
        else CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE
    )
    mem_desc.win32_handle = resource_handle
    mem_desc.win32_name = 0
    mem_desc.size = byte_count
    mem_desc.flags = CU_EXTERNAL_MEMORY_DEDICATED
    ext_mem = ctypes.c_void_p()
    _check(dll, dll.cuImportExternalMemory(ctypes.byref(ext_mem), ctypes.byref(mem_desc)), "cuImportExternalMemory")

    buf_desc = CUDA_EXTERNAL_MEMORY_BUFFER_DESC()
    buf_desc.offset = 0
    buf_desc.size = byte_count
    buf_desc.flags = 0
    dev_ptr = ctypes.c_ulonglong()
    _check(
        dll,
        dll.cuExternalMemoryGetMappedBuffer(ctypes.byref(dev_ptr), ext_mem, ctypes.byref(buf_desc)),
        "cuExternalMemoryGetMappedBuffer",
    )

    sem_desc = CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC()
    sem_desc.type = (
        CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32
        if is_vulkan
        else CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE
    )
    sem_desc.win32_handle = fence_handle
    sem_desc.win32_name = 0
    sem_desc.flags = 0
    ext_sem = ctypes.c_void_p()
    _check(
        dll,
        dll.cuImportExternalSemaphore(ctypes.byref(ext_sem), ctypes.byref(sem_desc)),
        "cuImportExternalSemaphore",
    )
    wait = CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS()
    wait.params.fence.value = fence_value
    wait.flags = 0
    _check(
        dll,
        dll.cuWaitExternalSemaphoresAsync(ctypes.byref(ext_sem), ctypes.byref(wait), 1, None),
        "cuWaitExternalSemaphoresAsync",
    )

    format_name = str(info.get("format_name") or "")
    channels = int(info["channels"])
    itemsize = itemsize_for_format(format_name)
    return ImportedCudaBuffer(
        device_ptr=int(dev_ptr.value),
        byte_count=byte_count,
        width=int(info["width"]),
        height=int(info["height"]),
        channels=channels,
        bytes_per_row=int(info["bytes_per_row"]),
        itemsize=itemsize,
        dtype_name=format_name,
        _ext_mem=ext_mem,
        _ext_sem=ext_sem,
        _dll=dll,
    )
