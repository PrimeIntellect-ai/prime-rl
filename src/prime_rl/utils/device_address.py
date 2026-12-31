import ctypes

import torch


def device_address(tensor: torch.Tensor) -> int:
    """Where kernels find a tensor, on the GPU or in page-locked host memory."""
    if tensor.is_cuda:
        return tensor.data_ptr()
    # PyTorch has loaded this library but does not expose the call
    cudart = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.partition('.')[0]}")
    address = ctypes.c_void_p()
    torch.cuda.check_error(
        cudart.cudaHostGetDevicePointer(ctypes.byref(address), ctypes.c_void_p(tensor.data_ptr()), 0)
    )
    return address.value
