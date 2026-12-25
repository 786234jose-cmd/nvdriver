"""ctypes bindings shared by the CUDA driver API test tools."""

import ctypes as C

DEVICE_PTR = C.c_uint64
HOST_PTR = C.c_void_p
SIZE = C.c_size_t

COPY_SIGNATURES = {
    "cuMemcpyHtoD": (DEVICE_PTR, HOST_PTR, SIZE),
    "cuMemcpyDtoH": (HOST_PTR, DEVICE_PTR, SIZE),
}

MEMORY_SIGNATURES = {
    "cuMemAlloc_v2": (C.POINTER(DEVICE_PTR), SIZE),
    "cuMemFree_v2": (DEVICE_PTR,),
    "cuCtxSynchronize": (),
    **{name + "_v2": args for name, args in COPY_SIGNATURES.items()},
}


def bind(cuda, signatures):
    for name, args in signatures.items():
        function = getattr(cuda, name)
        function.argtypes = args
        function.restype = C.c_int


class CudaError(RuntimeError):
    def __init__(self, operation, status):
        self.operation = operation
        self.status = status
        super().__init__(f"{operation} failed with CUDA status {status}")


def call(function, *args):
    status = function(*args)
    if status:
        raise CudaError(function.__name__, status)
