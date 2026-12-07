"""One-pass FLUX rotary embedding for CUDA BF16 inference."""

from functools import lru_cache

import torch

try:
    from torch.cuda.jiterator import _create_jit_fn
except ImportError:
    _create_jit_fn = None


# Each int32 carries two adjacent BF16 channels. Using int32 views for all
# three inputs prevents TensorIterator from promoting the packed bits to float.
_ROTATE_BF16 = r"""
template <typename T> T flux_rotate_bf16(T pair, T cos_bits, T sin_bits) {
    const unsigned int bits = (unsigned int)pair;
    const float x = __uint_as_float(bits << 16);
    const float y = __uint_as_float(bits & 0xffff0000u);
    const float c = __int_as_float(cos_bits);
    const float s = __int_as_float(sin_bits);
    const float re = __fsub_rn(__fmul_rn(x, c), __fmul_rn(y, s));
    const float im = __fadd_rn(__fmul_rn(y, c), __fmul_rn(x, s));
    unsigned int result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(im), "f"(re));
    return (T)result;
}
"""


@lru_cache(maxsize=None)
def _kernel(device: torch.device):
    if _create_jit_fn is not None and torch.version.cuda and torch.cuda.get_device_capability(device)[0] >= 8:
        return _create_jit_fn(_ROTATE_BF16)
    return None


_unavailable_devices: set[torch.device] = set()


def rotate(tokens: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
    """Rotate [batch, tokens, heads, channels] and return the SDPA head-major view."""
    if (tokens.is_cuda and tokens.dtype == torch.bfloat16 and tokens.is_contiguous()
            and tokens.storage_offset() % 2 == 0 and tokens.device not in _unavailable_devices
            and not (torch.is_grad_enabled() and (tokens.requires_grad or frequencies.requires_grad))):
        kernel = _kernel(tokens.device)
        if kernel is not None:
            phase = frequencies[:, None, :]
            try:
                packed = kernel(tokens.view(torch.int32), phase.real.view(torch.int32), phase.imag.view(torch.int32))
            except RuntimeError as error:
                # Some PyTorch builds lack a working runtime CUDA compiler.
                message = str(error).lower()
                if not any(word in message for word in ("nvrtc", "ptx", "jiterator")):
                    raise
                _unavailable_devices.add(tokens.device)
            else:
                return packed.view(tokens.dtype).transpose(1, 2)

    pairs = torch.view_as_complex(tokens.float().unflatten(-1, (-1, 2)))
    rotated = pairs * frequencies[:, None, :]
    return torch.view_as_real(rotated).flatten(-2).to(tokens.dtype).transpose(1, 2)
