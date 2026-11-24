import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors import sm120_decode


def _fake_deep_gemm(implementation=None, version="2.8.2+a5165ad.cu132"):
    return SimpleNamespace(
        __version__=version,
        m_grouped_fp8_fp4_gemm_nt_contiguous=(
            Mock() if implementation is None else implementation
        ),
    )


def test_bound_grouped_adapter_preserves_output_and_rejects_psum():
    device = torch.device("cuda", 1)
    data = SimpleNamespace(device=device)
    packed_scale = torch.empty(1, dtype=torch.int32)
    activations = weights = (data, packed_scale)
    layout = torch.empty(1, dtype=torch.int32)
    output = torch.ones(1, dtype=torch.bfloat16)
    native = Mock(side_effect=lambda _a, _b, out, _layout, **_: out.fill_(2))

    sm120_decode._grouped_gemm_for_device.cache_clear()
    try:
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=1),
            patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=lambda index: (12, 0) if index == 1 else (12, 1),
            ),
            patch.dict(sys.modules, {"deep_gemm": _fake_deep_gemm(native)}),
        ):
            assert sm120_decode._has_sm120_grouped_fp8_fp4_kernel(torch.device("cuda"))
            op = sm120_decode._sm120_grouped_op(device)
            assert sm120_decode._sm120_grouped_op(torch.device("cuda")) is op
            assert not sm120_decode._has_sm120_grouped_fp8_fp4_kernel(
                torch.device("cuda", 0)
            )
    finally:
        sm120_decode._grouped_gemm_for_device.cache_clear()

    assert op(activations, weights, output=output, grouped_layout=layout) is None
    assert native.call_args.args[2] is output
    assert output.item() == 2
    assert native.call_args.kwargs["recipe"] is None
    assert native.call_args.kwargs["recipe_a"] is None
    assert native.call_args.kwargs["recipe_b"] is None
    assert native.call_args.kwargs["compiled_dims"] == "nk"
    assert native.call_args.kwargs["disable_ue8m0_cast"] is False

    recipes = dict(recipe_a=(1, 128), recipe_b=(1, 32), disable_ue8m0_cast=True)
    op(activations, weights, output, layout, **recipes)
    assert all(native.call_args.kwargs[key] == value for key, value in recipes.items())
    native.reset_mock()

    for options in ({"use_psum_layout": True}, {"expected_m_for_psum_layout": 16}):
        with TestCase().assertRaisesRegex(ValueError, "psum"):
            op(activations, weights, output, layout, **options)
    with TestCase().assertRaisesRegex(RuntimeError, "prepacked int32 scales"):
        op((data, torch.ones(1)), weights, output, layout)
    native.assert_not_called()


def test_grouped_adapter_requires_deep_gemm_sm120_support():
    sm120_decode._grouped_gemm_for_device.cache_clear()
    try:
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
        ):
            device = torch.device("cuda")
            with patch.dict(sys.modules, {"deep_gemm": None}):
                assert not sm120_decode._has_sm120_grouped_fp8_fp4_kernel(device)
            with patch.dict(
                sys.modules,
                {"deep_gemm": _fake_deep_gemm(version="2.8.1")},
            ):
                assert not sm120_decode._has_sm120_grouped_fp8_fp4_kernel(device)
            with patch.dict(
                sys.modules,
                {
                    "deep_gemm": SimpleNamespace(
                        __version__="2.8.2",
                        m_grouped_fp8_fp4_gemm_nt_contiguous=None,
                    )
                },
            ):
                assert not sm120_decode._has_sm120_grouped_fp8_fp4_kernel(device)
            with patch.dict(
                sys.modules, {"deep_gemm": _fake_deep_gemm(version="2.8.2")}
            ):
                assert sm120_decode._has_sm120_grouped_fp8_fp4_kernel(device)
    finally:
        sm120_decode._grouped_gemm_for_device.cache_clear()


def test_grouped_decode_accumulates_into_caller_output():
    device = torch.device("cuda")
    op = sm120_decode._sm120_grouped_op(device)
    m, n, k = 128, 128, 128
    activation = torch.ones((m, k), device=device).to(torch.float8_e4m3fn)
    # Packed UE8M0 scales of 1.0 in the TMA-aligned MN-major layout.
    activation_scales = torch.empty_strided(
        (m, 1), (1, m), device=device, dtype=torch.int32
    ).fill_(0x7F)
    # Two E2M1 values of +1.0 in each byte.
    weight = torch.full((1, n, k // 2), 0x22, device=device, dtype=torch.int8)
    weight_scales = torch.empty_strided(
        (1, n, 1), (n, 1, n), device=device, dtype=torch.int32
    ).fill_(0x7F7F7F7F)
    output = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    groups = torch.zeros((m,), device=device, dtype=torch.int32)

    result = op(
        (activation, activation_scales),
        (weight, weight_scales),
        output,
        groups,
        recipe_a=(1, 128),
        recipe_b=(1, 32),
    )

    assert result is None
    assert torch.all(output == k)


if __name__ == "__main__":
    test_bound_grouped_adapter_preserves_output_and_rejects_psum()
    test_grouped_adapter_requires_deep_gemm_sm120_support()
    test_grouped_decode_accumulates_into_caller_output()
    print("PASS test_grouped_decode_accumulates_into_caller_output")
