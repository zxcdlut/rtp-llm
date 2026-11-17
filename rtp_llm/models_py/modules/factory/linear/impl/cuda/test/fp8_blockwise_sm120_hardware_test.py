"""SM120 hardware gate for the CUTLASS blockwise FP8 linear backend."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.device.device_type import DeviceType
from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
from rtp_llm.model_loader.weight_module import CompositeWeight
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules.factory.linear import LinearFactory
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_vllm_blockwise_sm120_linear import (
    CudaFp8VllmBlockwiseLinear,
)
from rtp_llm.models_py.utils.arch import is_sm120


class Sm120Fp8BlockwiseLinearHardwareTest(unittest.TestCase):
    @staticmethod
    def _quantized_blockwise_reference(
        activation: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, K = weight.shape
        kernel_K = ((K + 127) // 128) * 128
        if K != kernel_K:
            act_padded = activation.new_zeros((activation.shape[0], kernel_K))
            act_padded[:, :K].copy_(activation)
        else:
            act_padded = activation
        act_fp8, act_scales = sgl_per_token_group_quant_fp8(
            act_padded,
            group_size=128,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=False,
            scale_ue8m0=False,
            enable_v2=True,
        )
        dequant_act = (act_fp8.float() * act_scales.repeat_interleave(128, dim=1))[
            :, :K
        ]
        dequant_weight = (
            weight.float()
            * weight_scales.float()
            .repeat_interleave(128, dim=0)
            .repeat_interleave(128, dim=1)[:N, :K]
        )
        out = dequant_act @ dequant_weight.transpose(0, 1)
        if bias is not None:
            out = out + bias.float()
        return out

    @staticmethod
    def _assert_quantized_close(
        actual: torch.Tensor,
        expected: torch.Tensor,
        *,
        rtol: float = 2e-2,
        atol: float = 2e-2,
        max_rel_l2: float = 1e-2,
    ) -> None:
        actual_f = actual.float()
        expected_f = expected.float()
        assert torch.isfinite(actual_f).all(), "blockwise linear output is non-finite"
        rel_l2 = (
            (actual_f - expected_f).norm() / expected_f.norm().clamp_min(1e-10)
        ).item()
        assert rel_l2 < max_rel_l2, f"relative L2 error {rel_l2:.5f} >= {max_rel_l2}"
        torch.testing.assert_close(actual_f, expected_f, rtol=rtol, atol=atol)

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("SM120 hardware gate was scheduled without a CUDA device")
        if not is_sm120():
            self.skipTest(
                "SM120 hardware gate was scheduled on "
                f"compute capability {torch.cuda.get_device_capability()}"
            )
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(7)

    def test_cutlass_blockwise_linear_eager_and_cuda_graph(self) -> None:
        # Deliberately rectangular and non-uniform across output blocks: a
        # loader-side (N,K)->(K,N) reshape cannot hide behind square geometry
        # or all-one scales.
        # Simulate force_cpu_load_weights: post-processing sees a CPU tensor,
        # while exported_device identifies the final SM120 inference target.
        weight = (
            (torch.randn((384, 256), dtype=torch.float32, device=self.device) * 0.05)
            .to(torch.float8_e4m3fn)
            .cpu()
        )
        weight_scale = torch.tensor(
            [[0.50, 0.75], [1.00, 1.25], [1.50, 1.75]], dtype=torch.float32
        )

        quant_config = Fp8BlockWiseQuantConfig(prefer_sm120_blockwise=True)
        loader = PerBlockFp8Weight.__new__(PerBlockFp8Weight)
        loader.quant_config = quant_config
        loader.kernel = SimpleNamespace(name="kernel")
        loader.scale = SimpleNamespace(name="scale")
        exported_device = SimpleNamespace(
            get_device_type=lambda: DeviceType.Cuda,
            get_device_id=lambda: self.device.index,
            maybe_rewrite_weight_by_key=lambda _key, value, **_kwargs: value,
        )
        with patch.object(
            CompositeWeight,
            "_postprocess",
            return_value={"kernel": weight, "scale": weight_scale},
        ):
            processed = loader._postprocess(
                {"kernel": weight, "scale": weight_scale},
                "cpu",
                SimpleNamespace(exported_device=exported_device, use_swizzleA=False),
            )

        self.assertEqual(processed["kernel"].device.type, "cpu")
        self.assertEqual(tuple(processed["kernel"].shape), (384, 256))
        self.assertEqual(tuple(processed["scale"].shape), (3, 2))
        processed = {key: value.to(self.device) for key, value in processed.items()}
        linear = LinearFactory.create_linear(
            processed["kernel"],
            None,
            processed["scale"],
            quant_config,
        )
        self.assertIsInstance(linear, CudaFp8VllmBlockwiseLinear)

        # 1/3 cover swap-AB M <= 64 & M % 4 != 0; 260 and 384 exercise the
        # generic CUTLASS dispatch beyond the tuned 64/65 and 256/257 boundary cases.
        for rows in (1, 3, 64, 65, 256, 257, 260, 384):
            with self.subTest(rows=rows):
                activation = torch.randn(
                    (rows, 256), dtype=torch.bfloat16, device=self.device
                )
                eager = linear(activation)
                reference = self._quantized_blockwise_reference(
                    activation, processed["kernel"], processed["scale"]
                )
                self._assert_quantized_close(eager, reference)
                with self.assertRaises(AssertionError):
                    self._assert_quantized_close(eager, reference * 0.5)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    graph_output = linear(activation)
                activation.copy_(torch.randn_like(activation))
                graph.replay()
                torch.cuda.synchronize(self.device)
                replay_output = graph_output.clone()
                eager_after_update = linear(activation)
                torch.testing.assert_close(replay_output, eager_after_update)

    def test_cutlass_blockwise_linear_partial_blocks(self) -> None:
        for n, k in ((2112, 256), (128, 193), (129, 257)):
            with self.subTest(n=n, k=k):
                weight = (torch.randn(n, k, device=self.device) * 0.05).to(
                    torch.float8_e4m3fn
                )
                scales = (
                    torch.rand((n + 127) // 128, (k + 127) // 128, device=self.device)
                    + 0.5
                )
                bias = torch.randn(n, dtype=torch.bfloat16, device=self.device)
                linear = LinearFactory.create_linear(
                    weight,
                    bias,
                    scales,
                    Fp8BlockWiseQuantConfig(prefer_sm120_blockwise=True),
                )
                self.assertIsInstance(linear, CudaFp8VllmBlockwiseLinear)
                activation = torch.randn(3, k, dtype=torch.bfloat16, device=self.device)
                output = torch.empty(3, n, dtype=torch.bfloat16, device=self.device)
                eager = linear(activation, out=output)
                self.assertIs(eager, output)
                reference = self._quantized_blockwise_reference(
                    activation, weight, scales, bias=bias
                )
                self._assert_quantized_close(eager, reference)
                with self.assertRaises(AssertionError):
                    self._assert_quantized_close(
                        eager,
                        self._quantized_blockwise_reference(
                            activation, weight, scales * 0.5, bias=bias
                        ),
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = linear(activation)
                activation.copy_(torch.randn_like(activation))
                graph.replay()
                torch.cuda.synchronize(self.device)
                torch.testing.assert_close(captured, linear(activation))

    def test_cutlass_blockwise_linear_rejects_unaligned_output_d(self) -> None:
        weight = (torch.randn((256, 256), device=self.device) * 0.05).to(
            torch.float8_e4m3fn
        )
        scales = torch.ones((2, 2), dtype=torch.float32, device=self.device)
        linear = LinearFactory.create_linear(
            weight,
            None,
            scales,
            Fp8BlockWiseQuantConfig(prefer_sm120_blockwise=True),
        )
        self.assertIsInstance(linear, CudaFp8VllmBlockwiseLinear)
        activation = torch.randn(1, 256, dtype=torch.bfloat16, device=self.device)
        raw = torch.empty((1, 257), dtype=torch.bfloat16, device=self.device)
        unaligned_d = raw[:, 1:]
        self.assertTrue(unaligned_d.is_contiguous())
        self.assertNotEqual(unaligned_d.data_ptr() % 16, 0)
        with self.assertRaisesRegex(RuntimeError, "D must be 16-byte aligned for TMA"):
            linear(activation, out=unaligned_d)


if __name__ == "__main__":
    cuda_version = torch.version.cuda
    if not cuda_version or cuda_version.split(".", 1)[0] != "13":
        raise RuntimeError(f"CUDA 13 runtime required, got {cuda_version}")
    result = unittest.main(exit=False).result
    if result.testsRun == len(result.skipped):
        raise RuntimeError("No SM120 FP8 hardware test ran")
    raise SystemExit(int(not result.wasSuccessful()))
