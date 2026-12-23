"""Tests for NVFP4 Mamba checkpoint codec, Triton kernels, pool, and CLI resolution.

python -m unittest test/registered/mem_cache/test_nvfp4_checkpoint_store.py -v
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.mamba_checkpoint_pool import (
    MambaCheckpointPool,
    Nvfp4CheckpointStore,
    _warmup_nvfp4_checkpoint_kernels,
    resolve_mamba_checkpoint_format,
    resolve_mamba_checkpoint_size,
)
from sglang.srt.mem_cache.pool_host.mamba_state_codec import MambaStateCodec
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")


def _cuda_supports_fp8() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


class TestNvfp4CheckpointCodecCPU(unittest.TestCase):
    def test_hicache_assembler_projects_the_checkpoint_slot_space(self):
        from sglang.srt.mem_cache.device_pool_info import (
            DevicePoolInfo,
            MambaStateBufferInfo,
        )
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            _checkpoint_storage_tag,
            _mamba_host_inputs,
            _mamba_layer_mapping,
        )

        dtype = torch.bfloat16
        src = DevicePoolInfo(
            pool_name=PoolName.MAMBA,
            indices_from_pool=PoolName.MAMBA,
            layer_ids=(2, 5),
            buffer_info=MambaStateBufferInfo(
                temporal=torch.empty(2, 3, 4, 32, 64, dtype=dtype),
                conv=(torch.empty(2, 3, 24, 3, dtype=dtype),),
            ),
        )
        active = SimpleNamespace(get_device_pool_infos=lambda: (src,))
        state = SimpleNamespace(ckpt_pool=None)
        params = SimpleNamespace(
            mtp_draft_mamba_pools=(),
            token_to_kv_pool_allocator=SimpleNamespace(state=state),
        )
        self.assertIs(_mamba_host_inputs(params, active)[0], active)
        for codec in (None, MambaStateCodec("nvfp4", (4, 32, 64), dtype)):
            pool = MambaCheckpointPool(
                num_layers=2,
                num_slots=11,
                num_heads=4,
                head_v_dim=32,
                head_k_dim=64,
                conv_shapes=[(24, 3)],
                conv_dtype=dtype,
                temporal_dtype=dtype,
                device="cpu",
                codec=codec,
            )
            state.ckpt_pool = pool
            picked, info = _mamba_host_inputs(params, active)
            self.assertIs(picked, pool)
            tag = _checkpoint_storage_tag(pool, info)
            self.assertIn("nvfp4_v1" if codec else "int8_v1", tag)
            self.assertNotEqual(
                tag,
                _checkpoint_storage_tag(
                    pool,
                    SimpleNamespace(
                        buffer_info=info.buffer_info,
                        layer_ids=tuple(reversed(info.layer_ids)),
                    ),
                ),
            )
            self.assertEqual(_mamba_layer_mapping(info, 2), {0: 0, 3: 1})
            self.assertEqual(info.buffer_info.temporal.shape[:2], (2, 12))
            self.assertIs(info.buffer_info.conv[0], pool.conv[0])
            if codec:
                self.assertIs(info.buffer_info.temporal, pool.temporal.packed)
            else:
                self.assertIs(info.buffer_info.temporal, pool.temporal.qdata)
                self.assertIs(info.buffer_info.conv[1], pool.temporal.scale)
        params.mtp_draft_mamba_pools = (active,)
        with self.assertRaisesRegex(ValueError, "draft"):
            _mamba_host_inputs(params, active)

    def test_packed_load_back_uses_checkpoint_indices_only(self):
        from unittest.mock import Mock

        from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        for held in (False, True):
            for success, anchor in (
                (True, None),
                (False, None),
                (False, torch.tensor([9])),
            ):
                with self.subTest(held=held, success=success, anchor=anchor):
                    kv = SimpleNamespace(
                        holds_mamba=held,
                        mamba_pool_idx=7 if held else None,
                        mamba_cow_src_index=None,
                        mamba_needs_clear=True,
                    )
                    req = SimpleNamespace(kv=kv, last_node=1, mamba_host_hit_length=1)
                    slot = torch.tensor([5])
                    ckpt = torch.tensor([32])
                    storage = Mock()
                    storage.take_state_slots.return_value = slot
                    tree = Mock()
                    tree.component_has_host_value_only.return_value = True
                    tree.get_component_device_value.side_effect = lambda node, ct: (
                        ckpt if node == 2 else anchor
                    )
                    comp = SimpleNamespace(
                        tree_core=tree,
                        component_type="mamba",
                        quantizes_checkpoints=True,
                        _state=lambda: (storage, 0),
                    )
                    comp._alloc_request_state_slot = lambda r: (
                        MambaComponent._alloc_request_state_slot(comp, r)
                    )
                    comp.prepare_load_back = lambda *a, **kw: (
                        MambaComponent.prepare_load_back(comp, *a, **kw)
                    )
                    comp.finalize_load_back = lambda *a: (
                        MambaComponent.finalize_load_back(comp, *a)
                    )
                    cache = Mock(_components_tuple=(comp,))
                    cache._load_back_transfers.return_value = success
                    self.assertEqual(
                        UnifiedRadixCache.load_back(cache, 2, req=req), success
                    )
                    self.assertIsNone(
                        cache._load_back_transfers.call_args.kwargs["req"]
                    )
                    self.assertIs(kv.mamba_cow_src_index, ckpt if success else anchor)
                    if success or anchor is not None:
                        self.assertFalse(kv.mamba_needs_clear)
                        self.assertEqual(kv.mamba_pool_idx, 7 if held else 5)
                        storage.free_state_slots.assert_not_called()
                    elif held:
                        self.assertTrue(kv.mamba_needs_clear)
                        self.assertEqual(kv.mamba_pool_idx, 7)
                        storage.free_state_slots.assert_not_called()
                    else:
                        self.assertIsNone(kv.mamba_pool_idx)
                        storage.free_state_slots.assert_called_once_with(0, slot)

    def test_codec_validation_and_layout(self):
        codec = MambaStateCodec("nvfp4", (32, 128, 128), torch.bfloat16)
        elements = 32 * 128 * 128
        self.assertEqual(codec.data_bytes, elements // 2)
        self.assertEqual(codec.scale_bytes, elements // 16)
        self.assertEqual(codec.row_bytes % 16, 0)
        bf16_bytes = elements * 2
        # NVFP4 uses 0.5 + 1/16 = 0.5625 B/elem vs 2.0 B/elem -> ~71.9% temporal savings.
        self.assertLess(codec.row_bytes / bf16_bytes, 0.30)

        with self.assertRaises(ValueError):
            MambaStateCodec("fp8", (8, 16, 16), torch.bfloat16)
        with self.assertRaises(ValueError):
            MambaStateCodec("nvfp4", (8, 16, 16), torch.float32)
        with self.assertRaises(ValueError):
            MambaStateCodec("nvfp4", (8, 16, 24), torch.bfloat16)
        with self.assertRaises(ValueError):
            MambaStateCodec("nvfp4", (0, 16, 16), torch.bfloat16)

    def test_encode_decode_roundtrip_and_edge_cases(self):
        torch.manual_seed(42)
        codec = MambaStateCodec("nvfp4", (4, 32, 64), torch.bfloat16)
        s = (torch.randn(2, 3, 4, 32, 64) * 6e-2).bfloat16()
        packed = codec.encode(s)
        self.assertEqual(packed.shape, (2, 3, codec.row_bytes))
        self.assertEqual(packed.dtype, torch.uint8)
        rec = codec.decode(packed)
        self.assertEqual(rec.shape, s.shape)
        self.assertEqual(rec.dtype, torch.bfloat16)
        rel = (rec.float() - s.float()).norm() / s.float().norm()
        self.assertLess(rel.item(), 0.12, f"NVFP4 rel err too high: {rel}")

        # Zero state should round-trip to exact zeros without NaN/Inf.
        zeros = torch.zeros(1, 1, 4, 32, 64, dtype=torch.bfloat16)
        rec_z = codec.decode(codec.encode(zeros))
        self.assertTrue(torch.isfinite(rec_z).all())
        self.assertEqual(rec_z.abs().max().item(), 0.0)

        # Tiny & large dynamic range states must remain finite and well-bounded.
        for scale in (1e-6, 1e3):
            x = (torch.randn(1, 2, 4, 32, 64) * scale).bfloat16()
            y = codec.decode(codec.encode(x))
            self.assertTrue(torch.isfinite(y).all())
            r = (y.float() - x.float()).norm() / x.float().norm()
            self.assertLess(r.item(), 0.15)

    def test_pool_roundtrip_and_exact_mem_estimate_cpu(self):
        torch.manual_seed(0)
        L, H, V, K = 3, 4, 32, 64
        codec = MambaStateCodec("nvfp4", (H, V, K), torch.bfloat16)
        kw = dict(
            num_layers=L,
            num_slots=16,
            num_heads=H,
            head_v_dim=V,
            head_k_dim=K,
            conv_shapes=[(4, K)],
            conv_dtype=torch.bfloat16,
            temporal_dtype=torch.bfloat16,
            codec=codec,
        )
        est = MambaCheckpointPool.estimate_mem_usage_bytes(**kw)
        pool = MambaCheckpointPool(**kw, device="cpu")
        self.assertEqual(est["qdata"] + est["scale"] + est["conv"], est["total"])
        self.assertEqual(est["total"], pool.mem_usage_bytes())
        self.assertIsInstance(pool.temporal, Nvfp4CheckpointStore)

        active = SimpleNamespace(
            mamba_cache=SimpleNamespace(
                temporal=(torch.randn(L, 8, H, V, K) * 0.1).bfloat16(),
                conv=[(torch.randn(L, 8, 4, K) * 0.1).bfloat16()],
            )
        )
        src = torch.tensor([1, 3])
        ckpt = pool.alloc(2)
        dst = torch.tensor([5, 6])
        pool.store_from_active(active, src, ckpt)
        pool.load_to_active(active, ckpt, dst)

        rel = (
            active.mamba_cache.temporal[:, dst].float()
            - active.mamba_cache.temporal[:, src].float()
        ).norm() / active.mamba_cache.temporal[:, src].float().norm()
        self.assertLess(rel.item(), 0.12)
        self.assertTrue(
            torch.equal(
                active.mamba_cache.conv[0][:, dst], active.mamba_cache.conv[0][:, src]
            )
        )

    def test_ple_donate_reuse_and_branch(self):
        from sglang.srt.mem_cache.ple_state_pool import (
            NGramPool,
            PLECheckpoint,
            ShortConvPool,
        )

        kw = dict(
            num_layers=2,
            num_slots=6,
            num_heads=4,
            head_v_dim=32,
            head_k_dim=64,
            conv_shapes=[],
            conv_dtype=torch.bfloat16,
            temporal_dtype=torch.bfloat16,
            codec=MambaStateCodec("nvfp4", (4, 32, 64), torch.bfloat16),
        )
        pool = MambaCheckpointPool(**kw, device="cpu")
        active = SimpleNamespace(
            mamba_cache=SimpleNamespace(
                temporal=torch.randn(2, 4, 4, 32, 64, dtype=torch.bfloat16), conv=[]
            )
        )
        conv = ShortConvPool(
            size=3,
            layer_ids=[1, 7],
            state_shape=(8, 9),
            dtype=torch.bfloat16,
            device="cpu",
        )
        history = NGramPool(size=3, context_len=2, eos_token_id=17, device="cpu")
        pool.ple = PLECheckpoint(conv, history, pool.num_slots)
        estimate = pool.estimate_mem_usage_bytes(
            **kw, ple_bytes_per_slot=2 * 8 * 9 * 2 + 16
        )
        self.assertEqual(estimate["total"], pool.mem_usage_bytes())
        src = torch.tensor([1])
        slot = torch.tensor([6])
        conv.conv_state[:, src] = torch.randn(2, 1, 8, 9, dtype=torch.bfloat16)
        original = conv.conv_state[:, src].clone()
        ids = torch.tensor([[2**24 + 1, 17]])
        history.set_context(src, ids)
        pool.store_from_active(active, src, slot)
        conv.reset_slots(src)
        history.reset_slots(src)
        for target in (2, 3):
            dst = torch.tensor([target])
            pool.load_to_active(active, slot, dst)
            self.assertTrue(torch.equal(conv.conv_state[:, dst], original))
            self.assertTrue(torch.equal(history.get_context(dst), ids))
            conv.reset_slots(dst)
            history.reset_slots(dst)
        pool.ple.enable_direct_tracking()
        self.assertIs(conv.track_pool, pool.ple.conv)
        history.track_pool.set_context(slot, ids + 1)
        self.assertTrue(torch.equal(history.get_context(src), torch.full_like(ids, 17)))
        pool.load_to_active(active, slot, src)
        self.assertTrue(torch.equal(history.get_context(src), ids + 1))


class TestNvfp4CheckpointServerArgs(unittest.TestCase):
    def test_legacy_checkpoint_aliases(self):
        from sglang.srt.arg_groups.mamba_hook import handle_int8_mamba_checkpoint
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.server_args import ServerArgs

        for fmt in ("none", "nvfp4"):
            with (
                self.subTest(fmt=fmt),
                self.assertRaisesRegex(
                    ValueError, "conflicts with --enable-int8-mamba-checkpoint"
                ),
            ):
                handle_int8_mamba_checkpoint(
                    ServerArgs(
                        model_path="dummy",
                        enable_int8_mamba_checkpoint=True,
                        mamba_checkpoint_format=fmt,
                    )
                )

        args = ServerArgs(
            model_path="dummy",
            enable_int8_mamba_checkpoint=True,
            mamba_checkpoint_format="int8",
            int8_mamba_ckpt_size=64,
            mamba_checkpoint_size=64,
        )
        handle_int8_mamba_checkpoint(args)
        self.assertEqual(resolution_result(args, "mamba_checkpoint_format"), "int8")
        self.assertEqual(resolution_result(args, "mamba_checkpoint_size"), 64)
        self.assertTrue(resolution_result(args, "enable_int8_mamba_checkpoint"))

    def test_resolution_and_validation(self):
        from sglang.srt.arg_groups.mamba_hook import handle_int8_mamba_checkpoint
        from sglang.srt.arg_groups.overrides import (
            resolution_result,
            validate_declarations,
        )
        from sglang.srt.server_args import ServerArgs

        # 1. Explicit nvfp4 + size passes upstream resolvable=True whitelist.
        args = ServerArgs(
            model_path="dummy",
            mamba_checkpoint_format="nvfp4",
            mamba_checkpoint_size=128,
        )
        handle_int8_mamba_checkpoint(args)
        validate_declarations(args, args._resolved_overrides)
        self.assertEqual(resolution_result(args, "mamba_checkpoint_format"), "nvfp4")
        self.assertFalse(resolution_result(args, "enable_int8_mamba_checkpoint"))
        self.assertEqual(resolution_result(args, "mamba_checkpoint_size"), 128)
        self.assertEqual(resolution_result(args, "int8_mamba_ckpt_size"), 128)

        # 2. Legacy alias maps to int8.
        legacy = ServerArgs(
            model_path="dummy",
            enable_int8_mamba_checkpoint=True,
            int8_mamba_ckpt_size=64,
        )
        handle_int8_mamba_checkpoint(legacy)
        validate_declarations(legacy, legacy._resolved_overrides)
        self.assertEqual(resolution_result(legacy, "mamba_checkpoint_format"), "int8")
        self.assertEqual(resolution_result(legacy, "mamba_checkpoint_size"), 64)

        # 3. 'none' disables checkpoint pool cleanly.
        none_args = ServerArgs(model_path="dummy", mamba_checkpoint_format="none")
        handle_int8_mamba_checkpoint(none_args)
        validate_declarations(none_args, none_args._resolved_overrides)
        self.assertIsNone(resolution_result(none_args, "mamba_checkpoint_format"))

        # 4. Conflicting sizes rejected.
        with self.assertRaisesRegex(ValueError, "Conflicting checkpoint sizes"):
            handle_int8_mamba_checkpoint(
                ServerArgs(
                    model_path="dummy",
                    mamba_checkpoint_format="nvfp4",
                    mamba_checkpoint_size=128,
                    int8_mamba_ckpt_size=64,
                )
            )

        for fmt in ("nvfp4", "int8"):
            args = ServerArgs(
                model_path="dummy",
                enable_hierarchical_cache=True,
                mamba_checkpoint_format=fmt,
            )
            handle_int8_mamba_checkpoint(args)
            self.assertEqual(resolution_result(args, "mamba_checkpoint_format"), fmt)
        for bad_kw, pattern in [
            (
                {
                    "enable_hierarchical_cache": True,
                    "hicache_storage_backend": "mooncake",
                },
                "optional file storage",
            ),
            (
                {
                    "enable_hierarchical_cache": True,
                    "hicache_host_memory_mode": "buffer_only",
                },
                "optional file storage",
            ),
            (
                {"enable_hierarchical_cache": True, "speculative_algorithm": "EAGLE"},
                "non-speculative",
            ),
            ({"radix_cache_backend": "custom"}, "--radix-cache-backend"),
            ({"enable_lmcache": True}, "--enable-lmcache"),
            ({"enable_unified_memory": True}, "--enable-unified-memory"),
        ]:
            with self.assertRaisesRegex(ValueError, pattern):
                handle_int8_mamba_checkpoint(
                    ServerArgs(
                        model_path="dummy",
                        mamba_checkpoint_format="nvfp4",
                        **bad_kw,
                    )
                )

    def test_checkpoint_hicache_layout(self):
        from sglang.srt.arg_groups.hicache_hook import (
            handle_hicache,
            handle_hicache_ratio_default,
        )
        from sglang.srt.arg_groups.mamba_hook import handle_int8_mamba_checkpoint
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.server_args import ServerArgs

        def check(**kw):
            args = ServerArgs(model_path="dummy", enable_hierarchical_cache=True, **kw)
            handle_hicache_ratio_default(args)
            handle_int8_mamba_checkpoint(args)
            handle_hicache(args)
            return resolution_result(args, "hicache_mem_layout")

        for layout in ("layer_first", "page_head", "page_unified"):
            for flag in (
                {"mamba_checkpoint_format": "nvfp4"},
                {"enable_int8_mamba_checkpoint": True},
            ):
                with self.subTest(layout=layout, flag=flag):
                    with self.assertRaisesRegex(ValueError, "--hicache-mem-layout"):
                        check(hicache_mem_layout=layout, **flag)
        self.assertEqual(
            check(mamba_checkpoint_format="int8", hicache_io_backend="direct"),
            "page_first_direct",
        )
        self.assertEqual(check(mamba_checkpoint_format="nvfp4"), "page_first")
        self.assertEqual(
            check(mamba_checkpoint_format="none", hicache_mem_layout="layer_first"),
            "layer_first",
        )

    def test_resolve_helpers(self):
        self.assertIsNone(resolve_mamba_checkpoint_format(None))
        self.assertEqual(
            resolve_mamba_checkpoint_format(
                SimpleNamespace(
                    mamba_checkpoint_format="nvfp4", enable_int8_mamba_checkpoint=False
                )
            ),
            "nvfp4",
        )
        self.assertIsNone(
            resolve_mamba_checkpoint_format(
                SimpleNamespace(
                    mamba_checkpoint_format="none", enable_int8_mamba_checkpoint=True
                )
            )
        )
        self.assertEqual(
            resolve_mamba_checkpoint_size(
                SimpleNamespace(mamba_checkpoint_size=None, int8_mamba_ckpt_size=None),
                32,
            ),
            64,
        )


@unittest.skipUnless(_cuda_supports_fp8(), "needs CUDA SM89+ GPU")
class TestNvfp4CheckpointTritonGPU(unittest.TestCase):
    def test_ple_varlen_writes_to_separate_track_pool(self):
        from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_varlen_conv

        x = torch.randn(15, 128, device="cuda", dtype=torch.bfloat16)
        state = x.new_zeros((3, 128, 9))
        track = x.new_full((8, 128, 9), -1)
        weight = x.new_ones((128, 1, 4))

        def idx(values):
            return torch.tensor(values, device="cuda", dtype=torch.long)

        fused_qwen4_varlen_conv(
            x,
            weight,
            state,
            idx([1, 2]),
            idx([0, 12, 15]),
            idx([0] * 12 + [1] * 3),
            idx(list(range(12)) + [0, 1, 2]),
            3,
            track_indices=idx([7, 0]),
            track_offsets=idx([10, 1]),
            track_state=track,
        )
        self.assertTrue(torch.equal(state[1], x[3:12].T))
        self.assertTrue(torch.equal(track[7], x[1:10].T))
        self.assertTrue((track[:7] == -1).all().item())

    def test_ple_checkpoint_after_capture(self):
        from sglang.srt.mem_cache.ple_state_pool import (
            NGramPool,
            PLECheckpoint,
            ShortConvPool,
        )
        from sglang.srt.mem_cache.state_vmm_backing import SlotStateVmmOwner

        owner = SlotStateVmmOwner(device="cuda", reserved_slots=128)
        try:
            conv = ShortConvPool(
                size=128,
                layer_ids=[1, 5],
                state_shape=(64, 9),
                dtype=torch.bfloat16,
                device="cuda",
                slot_backing=owner,
            )
            history = NGramPool(
                size=128,
                context_len=2,
                eos_token_id=17,
                device="cuda",
                slot_backing=owner,
            )
            ple = PLECheckpoint(conv, history, 256, owner)
            ple.enable_direct_tracking()
            ptr = conv.track_pool.layer_cache(5).data_ptr()
            owner.finalize(4)
            conv.finalize_slots(4)
            history.finalize_slots(4)
            ple.finalize_slots(8)
            self.assertEqual(conv.track_pool.layer_cache(5).data_ptr(), ptr)
            self.assertEqual(conv.track_pool.layer_cache(5).shape[0], 9)
            self.assertEqual(history.track_pool.context.shape, (9, 2))
            self.assertTrue((history.track_pool.context == 17).all().item())
            idx = torch.tensor([8], device="cuda")
            dst = torch.tensor([4], device="cuda")
            conv.track_pool.layer_cache(5)[idx] = 3
            history.track_pool.set_context(
                idx, torch.tensor([[17, 2**24 + 1]], device="cuda")
            )
            ple.restore(idx, dst)
            self.assertTrue((conv.layer_cache(5)[dst] == 3).all().item())
            self.assertTrue(
                torch.equal(
                    history.get_context(dst), history.track_pool.get_context(idx)
                )
            )
        finally:
            torch.cuda.synchronize()
            owner.close()

    def test_checkpoint_pool_after_capture(self):
        from sglang.srt.mem_cache.state_vmm_backing import SlotStateVmmOwner

        owner = SlotStateVmmOwner(device="cuda", reserved_slots=128)
        try:
            codec = MambaStateCodec("nvfp4", (4, 64, 128), torch.bfloat16)
            pool = MambaCheckpointPool(
                num_layers=2,
                num_slots=256,
                num_heads=4,
                head_v_dim=64,
                head_k_dim=128,
                conv_shapes=[(4, 128)],
                conv_dtype=torch.bfloat16,
                device="cuda",
                codec=codec,
                slot_backing=owner,
            )
            ptr = pool.temporal.packed[1].data_ptr()
            owner.finalize(8)
            pool.finalize_slots(16)
            self.assertEqual(pool.temporal.packed.shape[1], 17)
            self.assertEqual(pool.temporal.packed[1].data_ptr(), ptr)
            self.assertEqual(pool.conv[0].shape[1], 17)
            self.assertEqual(pool.allocator.available_size(), 16)
            state = torch.randn(2, 2, 4, 64, 128, device="cuda").bfloat16()
            conv = torch.randn(2, 2, 4, 128, device="cuda").bfloat16()
            active = SimpleNamespace(
                mamba_cache=SimpleNamespace(temporal=state, conv=[conv])
            )
            src, dst, slot = torch.tensor([[0], [1], [16]], device="cuda")
            pool.store_from_active_masked(active, src == 0, src, slot)
            pool.load_to_active(active, slot, dst)
            self.assertTrue(torch.equal(conv[:, 1], conv[:, 0]))
            ref = codec.decode(codec.encode(state[:, 0]))
            self.assertTrue(torch.equal(state[:, 1], ref))
        finally:
            torch.cuda.synchronize()
            owner.close()

    def test_hicache_unaligned_rows_and_reordered_pages(self):
        from sglang.kernels.ops.mamba.transfer_mamba import transfer_kv_mamba_pf_lf

        torch.manual_seed(200)
        layers = 9
        src = torch.tensor([3, 0, 2], device="cuda")
        dst = torch.tensor([4, 2, 1], device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for width in (16, 32, 48, 64, 112, 128, 144, 16368, 16384, 16400, 442384):
                with self.subTest(width=width):
                    page = torch.randint(
                        0,
                        256,
                        (4, layers, 1, width),
                        dtype=torch.uint8,
                        pin_memory=True,
                    )
                    result = torch.full(
                        (layers, 6, width), 173, dtype=torch.uint8, device="cuda"
                    )

                    def copy():
                        for layer in range(layers):
                            transfer_kv_mamba_pf_lf(
                                page,
                                result[layer],
                                src,
                                dst,
                                layer,
                                width,
                                layers * width,
                            )

                    copy()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        copy()
                    for _ in range(2):
                        result.fill_(173)
                        graph.replay()
                        expected = torch.full(
                            (layers, 6, width), 173, dtype=torch.uint8
                        )
                        expected[:, dst.cpu()] = page[src.cpu(), :, 0].transpose(0, 1)
                        self.assertTrue(torch.equal(result.cpu(), expected))
                        src.copy_(src.roll(1))
                        dst.copy_(dst.roll(-1))

    def _file_round_trip(self, host, pages):
        import tempfile
        from pathlib import Path

        from sglang.srt.mem_cache.hicache_storage import (
            HiCacheFile,
            HiCacheStorageConfig,
            PoolName,
        )

        cfg = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="test",
        )
        with tempfile.TemporaryDirectory() as path:
            from unittest.mock import patch

            with patch.dict(
                "os.environ", {"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": path}
            ):
                store = HiCacheFile(cfg, file_path=path)
            self.assertEqual(store.file_path, path)
            try:
                for slot in pages.tolist():
                    key = str(slot)
                    expected = host.get_data_page(slot).clone()
                    self.assertTrue(store._write_page(PoolName.MAMBA, key, host, slot))
                    host.set_from_flat_data_page(slot, torch.zeros_like(expected))
                    self.assertTrue(store._read_page(PoolName.MAMBA, key, host, slot))
                    self.assertTrue(torch.equal(host.get_data_page(slot), expected))
                for page in Path(path).glob("*.bin"):
                    page.write_bytes(b"x")
                self.assertFalse(store._read_page(PoolName.MAMBA, key, host, slot))
                self.assertTrue(torch.equal(host.get_data_page(slot), expected))
            finally:
                store.close()

    def test_hicache_packed_eviction_and_repeated_load(self):
        from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

        torch.manual_seed(17)
        for fmt in ("nvfp4", "int8", "int8_fp32", "int8_fp16"):
            for backend in ("kernel", "direct"):
                with self.subTest(fmt=fmt, backend=backend):
                    layers = 3
                    dtype = torch.bfloat16
                    ssm_dtype = {
                        "int8_fp32": torch.float32,
                        "int8_fp16": torch.float16,
                    }.get(fmt, dtype)
                    codec = (
                        MambaStateCodec("nvfp4", (4, 32, 64), dtype)
                        if fmt == "nvfp4"
                        else None
                    )
                    pool = MambaCheckpointPool(
                        num_layers=layers,
                        num_slots=8,
                        num_heads=4,
                        head_v_dim=32,
                        head_k_dim=64,
                        conv_shapes=[(24, 3)],
                        conv_dtype=dtype,
                        device="cuda",
                        temporal_dtype=ssm_dtype,
                        codec=codec,
                    )
                    if codec:
                        from sglang.srt.mem_cache.ple_state_pool import (
                            NGramPool,
                            PLECheckpoint,
                            ShortConvPool,
                        )

                        ple_conv = ShortConvPool(
                            size=8,
                            layer_ids=[1, 7],
                            state_shape=(8, 9),
                            dtype=dtype,
                            device="cuda",
                        )
                        history = NGramPool(
                            size=8, context_len=2, eos_token_id=17, device="cuda"
                        )
                        pool.ple = PLECheckpoint(ple_conv, history, pool.num_slots)
                        ple_conv.conv_state.normal_()
                        history.context.random_(2**24, 2**30)
                    info = pool.hicache_buffers()
                    host = MambaPoolHost(
                        info,
                        2.0,
                        0,
                        device_capacity=pool.num_slots,
                        layout="page_first"
                        if backend == "kernel"
                        else "page_first_direct",
                    )
                    # Keep mmap registrations live until destroy() unregisters
                    # them, including on subtest failure.
                    self.addCleanup(host.destroy)
                    self.assertEqual(
                        host.get_size_per_token() * pool.num_slots,
                        pool.host_capacity_bytes,
                    )
                    self.assertEqual(
                        sum(t.nbytes for t in host.get_hybrid_pool_buffer()),
                        host.get_size_per_token() * host.size,
                    )
                    state = SimpleNamespace(
                        temporal=torch.randn(
                            layers, 8, 4, 32, 64, device="cuda", dtype=ssm_dtype
                        ),
                        conv=[
                            torch.randn(layers, 8, 24, 3, device="cuda", dtype=dtype)
                        ],
                    )
                    active = SimpleNamespace(mamba_cache=state)
                    src = torch.tensor([3, 1], device="cuda")
                    dst = torch.tensor([5, 7], device="cuda")
                    ids = pool.alloc(2)
                    pool.store_from_active(active, src, ids)
                    pool.load_to_active(active, ids, dst)
                    expected = state.temporal[:, dst].clone()
                    tensors = (info.temporal, *info.conv)
                    rows = [t[:, ids].clone() for t in tensors]
                    pages = host.alloc(2)
                    h = pages.cuda() if backend == "kernel" else pages
                    d = ids if backend == "kernel" else ids.cpu()
                    io = torch.cuda.Stream()
                    io.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(io):
                        host.backup_from_device_all_layer(pool, h, d, backend)
                    torch.cuda.current_stream().wait_stream(io)
                    torch.cuda.synchronize()
                    self._file_round_trip(host, pages)
                    pool.free(ids)
                    for _ in range(3):
                        new = pool.alloc(2)
                        for t in tensors:
                            t.zero_()
                        for extra in info.extra_checkpoint_buffers:
                            extra.zero_()
                        state.temporal[:, dst] = 0
                        state.conv[0][:, dst] = 0
                        d = new if backend == "kernel" else new.cpu()
                        io.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(io):
                            for layer in range(layers):
                                host.load_to_device_per_layer(
                                    pool, h, d, layer, backend
                                )
                        torch.cuda.current_stream().wait_stream(io)
                        for row, t in zip(rows, tensors):
                            self.assertTrue(
                                torch.equal(
                                    row.view(torch.uint8), t[:, new].view(torch.uint8)
                                )
                            )
                        pool.load_to_active(active, new, dst)
                        self.assertTrue(torch.equal(expected, state.temporal[:, dst]))
                        self.assertTrue(
                            torch.equal(state.conv[0][:, src], state.conv[0][:, dst])
                        )
                        if codec:
                            self.assertTrue(
                                torch.equal(
                                    ple_conv.conv_state[:, src],
                                    ple_conv.conv_state[:, dst],
                                )
                            )
                            self.assertTrue(
                                torch.equal(history.context[src], history.context[dst])
                            )
                        pool.free(new)
                    host.free(pages)
                    self.assertEqual(host.available_size(), host.size)
                    self.assertEqual(pool.available_size(), pool.num_slots)

    def test_triton_matches_pytorch_reference_bit_exact(self):
        torch.manual_seed(123)
        dev = "cuda"
        # Cover both power-of-2 full-K fast path and non-power-of-2 tile path.
        for L, H, V, K in (
            (2, 16, 128, 128),
            (2, 8, 64, 64),
            (2, 4, 32, 256),
            (2, 4, 48, 96),
        ):
            codec = MambaStateCodec("nvfp4", (H, V, K), torch.bfloat16)
            store = Nvfp4CheckpointStore(
                num_layers=L, num_slots=8, codec=codec, device=dev
            )
            active = (torch.randn(L, 8, H, V, K, device=dev) * 0.15).bfloat16()
            src_slots = torch.tensor([1, 4, 6], dtype=torch.int64, device=dev)
            ckpt_slots = torch.tensor([2, 5, 7], dtype=torch.int64, device=dev)
            dst_slots = torch.tensor([0, 2, 3], dtype=torch.int64, device=dev)

            store.store_from_pool(active, src_slots, ckpt_slots)
            ref_packed = codec.encode(active[:, src_slots])
            got_packed = store.packed[:, ckpt_slots]
            # Compare payload bytes (data + scale + 4-byte global_scale); trailing pad is unused.
            used_bytes = codec.data_bytes + codec.scale_bytes + 4
            self.assertTrue(
                torch.equal(got_packed[..., :used_bytes], ref_packed[..., :used_bytes]),
                f"Triton encode diverged from PyTorch reference for {(L, H, V, K)}",
            )

            out_active = torch.zeros_like(active)
            store.copy_to_pool(out_active, ckpt_slots, dst_slots)
            ref_decoded = codec.decode(ref_packed)
            self.assertTrue(
                torch.equal(out_active[:, dst_slots], ref_decoded),
                f"Triton decode diverged from PyTorch reference for {(L, H, V, K)}",
            )

    def test_normalization_rounding_at_bf16_midpoint(self):
        # Approximate division can round the block maximum to the other
        # side of a BF16 midpoint, changing the scale and multiple nibbles.
        for k in (96, 128, 256):
            codec = MambaStateCodec("nvfp4", (1, 16, k), torch.bfloat16)
            store = Nvfp4CheckpointStore(
                num_layers=1, num_slots=3, codec=codec, device="cuda"
            )
            x = torch.zeros((1, 2, 1, 16, k), dtype=torch.bfloat16, device="cuda")
            x[..., 0] = 0.5625
            x[..., 16] = -0.380859375
            x[..., 17] = 0.11572265625
            slot = torch.tensor([1], device="cuda")
            store.store_from_pool(x, slot, slot)
            store.store_layer_states(0, x[0, 1:], slot + 1)
            used = codec.data_bytes + codec.scale_bytes + 4
            ref = codec.encode(x[0, 1:])[0, :used]
            for dst in (1, 2):
                self.assertTrue(torch.equal(store.packed[0, dst, :used], ref))

    def test_warmup_does_not_mutate_live_slots(self):
        dev = "cuda"
        L, H, V, K = 2, 8, 64, 128
        codec = MambaStateCodec("nvfp4", (H, V, K), torch.bfloat16)
        pool = MambaCheckpointPool(
            num_layers=L,
            num_slots=4,
            num_heads=H,
            head_v_dim=V,
            head_k_dim=K,
            conv_shapes=[(4, K)],
            conv_dtype=torch.bfloat16,
            temporal_dtype=torch.bfloat16,
            codec=codec,
            device=dev,
        )
        pool.temporal.packed.fill_(0x5A)
        before = pool.temporal.packed.clone()
        cache_params = SimpleNamespace(
            shape=SimpleNamespace(temporal=(H, V, K), conv=[(4, K)]),
            dtype=SimpleNamespace(temporal=torch.bfloat16, conv=torch.bfloat16),
        )
        _warmup_nvfp4_checkpoint_kernels(pool, cache_params)
        self.assertTrue(torch.equal(pool.temporal.packed, before))

    def test_kda_decode_error_within_bound(self):
        try:
            from sglang.kernels.ops.attention.fla.kda import fused_recurrent_kda
        except (ImportError, ModuleNotFoundError) as e:
            self.skipTest(f"fla kernels unavailable: {e}")

        dev = "cuda"
        H, V, K = 32, 128, 128
        torch.manual_seed(0)

        def synth(T, s):
            torch.manual_seed(s)
            q = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.5
            k = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.5
            v = (torch.randn(1, T, H, V, device=dev) * 0.5).bfloat16()
            beta = torch.rand(1, T, H, device=dev, dtype=torch.bfloat16)
            g = -torch.rand(1, T, H, K, device=dev, dtype=torch.float32) * 0.1 - 0.005
            return q, k, v, g, beta

        def decode(state, inp):
            st = state.clone()
            o, _ = fused_recurrent_kda(
                q=inp[0],
                k=inp[1],
                v=inp[2],
                g=inp[3],
                beta=inp[4],
                scale=K**-0.5,
                initial_state=st,
                inplace_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=None,
            )
            return o.float()

        S = torch.zeros(1, H, V, K, device=dev, dtype=torch.float32)
        pre = synth(512, 0)
        fused_recurrent_kda(
            q=pre[0],
            k=pre[1],
            v=pre[2],
            g=pre[3],
            beta=pre[4],
            scale=K**-0.5,
            initial_state=S,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=None,
        )
        dec = synth(128, 1)
        o_ref = decode(S, dec)

        codec = MambaStateCodec("nvfp4", (H, V, K), torch.bfloat16)
        store = Nvfp4CheckpointStore(num_layers=1, num_slots=2, codec=codec, device=dev)
        active = torch.zeros(1, 2, H, V, K, device=dev, dtype=torch.bfloat16)
        active[0, 0] = S.squeeze(0).bfloat16()
        s0 = torch.tensor([0], dtype=torch.int64, device=dev)
        s1 = torch.tensor([1], dtype=torch.int64, device=dev)
        store.store_from_pool(active, s0, s1)
        store.copy_to_pool(active, s1, s1)

        o_nvfp4 = decode(active[0, 1].unsqueeze(0).float(), dec)
        rel = (o_nvfp4 - o_ref).norm() / o_ref.norm()
        print(
            f" [NVFP4 KDA 128-tok decode rel err = {rel.item():.5f}]",
            end="",
            flush=True,
        )
        self.assertLess(rel.item(), 5e-2, f"nvfp4 decode err {rel} too high")

    def test_prefill_graph_excludes_direct_tracking(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        backend = SimpleNamespace(
            is_draft_worker=False,
            req_to_token_pool=SimpleNamespace(tracks_in_ckpt_pool=True),
            _prefill_graph_extend_supported=lambda: True,
        )
        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            self.assertFalse(GDNAttnBackend.supports_prefill_graph_extend(backend))
            backend.req_to_token_pool.tracks_in_ckpt_pool = False
            self.assertTrue(GDNAttnBackend.supports_prefill_graph_extend(backend))

    def test_masked_decode_tracking_and_per_layer_prefill_encode(self):
        torch.manual_seed(99)
        dev = "cuda"
        for L, H, V, K in ((3, 8, 64, 128), (2, 4, 48, 96)):
            codec = MambaStateCodec("nvfp4", (H, V, K), torch.bfloat16)
            pool = MambaCheckpointPool(
                num_layers=L,
                num_slots=8,
                num_heads=H,
                head_v_dim=V,
                head_k_dim=K,
                conv_shapes=[(4, K)],
                conv_dtype=torch.bfloat16,
                temporal_dtype=torch.bfloat16,
                codec=codec,
                device=dev,
            )
            pool.temporal.packed.fill_(0x3C)
            pool.conv[0].zero_()
            active = SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    temporal=(torch.randn(L, 6, H, V, K, device=dev) * 0.2).bfloat16(),
                    conv=[(torch.randn(L, 6, 4, K, device=dev) * 0.2).bfloat16()],
                )
            )
            # Batch of 4: rows 0 & 2 masked True, row 1 False, row 3 dst=-1.
            mask = torch.tensor([True, False, True, True], device=dev)
            src_slots = torch.tensor([1, 2, 4, 5], dtype=torch.int64, device=dev)
            dst_slots = torch.tensor([2, 3, 6, -1], dtype=torch.int64, device=dev)
            before_slot3 = pool.temporal.packed[:, 3].clone()

            pool.store_from_active_masked(active, mask, src_slots, dst_slots)
            used = codec.data_bytes + codec.scale_bytes + 4
            ref_0 = codec.encode(active.mamba_cache.temporal[:, 1])
            ref_2 = codec.encode(active.mamba_cache.temporal[:, 4])
            self.assertTrue(
                torch.equal(pool.temporal.packed[:, 2, :used], ref_0[..., :used])
            )
            self.assertTrue(
                torch.equal(pool.temporal.packed[:, 6, :used], ref_2[..., :used])
            )
            self.assertTrue(torch.equal(pool.temporal.packed[:, 3], before_slot3))
            self.assertTrue(
                torch.equal(pool.conv[0][:, 2], active.mamba_cache.conv[0][:, 1])
            )
            self.assertTrue(
                torch.equal(pool.conv[0][:, 6], active.mamba_cache.conv[0][:, 4])
            )
            self.assertEqual(pool.conv[0][:, 3].abs().max().item(), 0.0)

            # Per-layer prefill tracking encode (bf16 & fp32 inputs).
            for src_dtype in (torch.bfloat16, torch.float32):
                layer_src = (torch.randn(2, H, V, K, device=dev) * 0.2).to(src_dtype)
                layer_dst = torch.tensor([4, 5], dtype=torch.int64, device=dev)
                other_before = pool.temporal.packed[0, layer_dst].clone()
                pool.store_layer_states(1, layer_src, layer_dst)
                ref_layer = codec.encode(layer_src)
                self.assertTrue(
                    torch.equal(
                        pool.temporal.packed[1, layer_dst, :used], ref_layer[..., :used]
                    )
                )
                self.assertTrue(
                    torch.equal(pool.temporal.packed[0, layer_dst], other_before)
                )


class TestDirectNvfp4TrackingStateStorage(unittest.TestCase):
    def test_lazy_tracking_uses_checkpoint_capacity(self):
        from unittest.mock import Mock

        from sglang.srt.mem_cache.allocation import alloc_tracking_slots

        state = SimpleNamespace(tracks_in_ckpt_pool=True, ckpt_pool=Mock())
        storage, tree = Mock(), Mock()
        storage.take_tracking_slot.return_value = True
        candidates = [(object(), 0), (object(), 1)]
        state.ckpt_pool.available_size.return_value = 2
        self.assertEqual(
            alloc_tracking_slots(storage, state, candidates, tree), [True, True]
        )
        tree.evict.assert_not_called()
        state.ckpt_pool.available_size.return_value = 1
        storage.take_tracking_slot.side_effect = [True, False]
        self.assertEqual(
            alloc_tracking_slots(storage, state, candidates, tree), [True, False]
        )
        tree.evict.assert_called_once()
        self.assertEqual(tree.evict.call_args.args[0].mamba_num, 1)
        tree.evict_for_alloc.assert_not_called()

    def test_state_only_end_encodes_direct_slot(self):
        from unittest.mock import Mock

        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
        from sglang.srt.runtime_context import get_context
        from sglang.test.tree_slots import slot_of, tree_slots_of

        cache = Mock()
        cache.req_to_token_pool.holds_state_slots = True
        cache.req_to_token_pool.get_mamba_ping_pong_keep_idx.return_value = 1
        storage = cache.kv_storage.return_value
        storage.tree_sub_pool.return_value = "mamba"
        storage.tracks_checkpoints.return_value = True
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=cache.req_to_token_pool,
            token_to_kv_pool_allocator=None,
            page_size=16,
            enable_mamba_extra_buffer=True,
            tree_slots=tree_slots_of(
                (ComponentType.FULL, ComponentType.MAMBA), checkpoint_interval=256
            ),
        )
        with get_context().override_server_args():
            component = MambaComponent(
                cache, params, slot_of(params, ComponentType.MAMBA)
            )
        component.tree_core = SimpleNamespace(page_size=params.page_size)
        req = SimpleNamespace(
            bidir_prefix_len=80,
            origin_input_ids=range(80),
            is_prefill_only=True,
            kv=SimpleNamespace(
                kv_committed_len=80,
                mamba_last_track_seqlen=64,
                mamba_pool_idx=torch.tensor(3),
                mamba_ping_pong_track_buffer=torch.tensor([7, 101]),
            ),
        )
        component._track_state_only_end(req, 80)
        storage.copy_state.assert_not_called()
        storage.store_checkpoint.assert_called_once()
        args = storage.store_checkpoint.call_args.kwargs
        self.assertEqual(args["active"].tolist(), [3])
        self.assertEqual(args["checkpoint"].tolist(), [101])
        self.assertEqual(req.kv.mamba_last_track_seqlen, 80)

    def test_ratio_one_active_pool_with_ckpt_tracking_lifecycle(self):
        from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
        from sglang.srt.mem_cache.kv.state_storage import StateStorage

        L, H, V, K = 2, 4, 16, 32
        codec = MambaStateCodec("nvfp4", (H, V, K), torch.bfloat16)
        ckpt_pool = MambaCheckpointPool(
            num_layers=L,
            num_slots=6,
            num_heads=H,
            head_v_dim=V,
            head_k_dim=K,
            conv_shapes=[(4, K)],
            conv_dtype=torch.bfloat16,
            temporal_dtype=torch.bfloat16,
            codec=codec,
            device="cpu",
        )
        # Active BF16 pool has ONLY 2 slots (ratio=1 for 2 concurrent requests!).
        active_slots = MambaSlotAllocator(size=2, device="cpu")
        storage = StateStorage(
            sub_pool="mamba",
            pool=SimpleNamespace(size=2, replayssm_write_pos=None),
            slots=active_slots,
            layer_map={0: 0, 1: 1},
            short_conv_pool=SimpleNamespace(enabled=False, clear=lambda: None),
            ngram_pool=SimpleNamespace(enabled=False, clear=lambda: None),
            ckpt_pool=ckpt_pool,
            enable_nvfp4_direct_tracking=True,
        )
        self.assertTrue(storage.tracks_in_ckpt_pool)
        self.assertIs(storage.track_allocator, ckpt_pool)

        table = SimpleNamespace(
            device="cpu",
            enable_mamba_extra_buffer=True,
            enable_mamba_extra_buffer_lazy=True,
            mamba_initial_tracking_slots=1,
            mamba_ping_pong_track_buffer_size=2,
            req_index_to_mamba_index_mapping=torch.zeros(4, dtype=torch.int32),
            req_index_to_mamba_ping_pong_track_buffer_mapping=torch.zeros(
                (4, 2), dtype=torch.int64
            ),
        )
        self.assertEqual(storage.fresh_request_slots(table), 1)

        def make_req():
            return SimpleNamespace(
                kv=SimpleNamespace(
                    holds_mamba=False,
                    mamba_pool_idx=None,
                    mamba_ping_pong_track_buffer=None,
                    mamba_ping_pong_empty=None,
                    mamba_cow_src_index=None,
                    mamba_needs_clear=False,
                )
            )

        r0, r1 = make_req(), make_req()
        self.assertEqual(storage.pending_request_slots(table, r0), 1)
        self.assertEqual(storage.pending_checkpoint_tracking_slots(table, r0), 1)

        # Admission counts tracking slots independently from active state.
        from unittest.mock import Mock

        from sglang.srt.mem_cache.prefill_budget import PrefillBudget

        cache = SimpleNamespace(req_to_token_pool=table, evict=Mock())
        budget = PrefillBudget(SimpleNamespace(state=storage, page_size=1), cache)
        held = ckpt_pool.alloc(5)
        self.assertTrue(budget.reserve_checkpoint_tracking(r0))
        self.assertFalse(budget.reserve_checkpoint_tracking(r1))
        self.assertEqual(cache.evict.call_args.args[0].mamba_num, 1)
        self.assertEqual(budget.pending_checkpoint_slots, 1)
        ckpt_pool.free(held)
        self.assertTrue(budget.reserve_checkpoint_tracking(r1))
        self.assertEqual(budget.pending_checkpoint_slots, 2)

        # Acquire 2 concurrent requests into a 2-slot active BF16 pool!
        storage.acquire(table, [r0, r1], [0, 1])
        self.assertEqual(active_slots.available_size(), 0)
        self.assertEqual(ckpt_pool.available_size(), 4)  # 6 - 2 tracking slots

        # Release r0 keeping tracking slot 0 (donated to radix tree):
        # BF16 working slot returns to active_slots; donated NVFP4 slot stays in ckpt_pool.
        storage.release(table, r0, mamba_ping_pong_track_buffer_to_keep=0)
        self.assertEqual(active_slots.available_size(), 1)
        self.assertEqual(ckpt_pool.available_size(), 4)

        # Release r1 without keeping: both its BF16 working slot & NVFP4 tracking slot return.
        storage.release(table, r1, mamba_ping_pong_track_buffer_to_keep=None)
        self.assertEqual(active_slots.available_size(), 2)
        self.assertEqual(ckpt_pool.available_size(), 5)


if __name__ == "__main__":
    unittest.main()
