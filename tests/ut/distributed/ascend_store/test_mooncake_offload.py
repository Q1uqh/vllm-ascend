# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-level scratch reuse, chunk snapshots, batching and failure fences."""

import ctypes
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, MambaSpec

from tests.ut.distributed.ascend_store.test_mooncake_hybrid import MemoryRangeStore, cpu_cache
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVTransferThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import kv_transfer, metadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import _LayerRevokeTask
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LayerwiseReuseLayout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import block_key_offload
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.block_key_offload import (
    BlockKeySnapshot,
    _load_entries,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    LoadSpec,
    ReqMeta,
    RequestTracker,
)


class TestMooncakeOffload(unittest.TestCase):
    def make_ring(self, buffers=1, hybrid=False, block_size=16, num_blocks=9, native_mtp=False):
        names = [f"model.layers.{layer}.kv" for layer in range(4)]
        spec = FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype="uint8")
        if native_mtp:
            names.append("model.layers.4.kv")
        config = SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[KVCacheGroupSpec(names, spec)],
            prefix_cache_retention_interval=None,
        )
        if hybrid:
            recurrent = MambaSpec(
                block_size=block_size, shapes=((block_size * 2,),), dtypes=("uint8",), mamba_cache_mode="align"
            )
            config.kv_cache_groups = [KVCacheGroupSpec(names[::2], spec), KVCacheGroupSpec(names[1::2], recurrent)]
        step = 2 if hybrid else buffers
        layout = LayerwiseReuseLayout(
            layers=(0, 1, 2, 3),
            cache_layer_indices={name: layer for layer, name in enumerate(names)},
            kv_cache_tensors=(),
            cache_view_sizes={},
            prefetch_layer_map={layer: (layer - step,) for layer in range(step, 4)},
            independent_layers=[],
            num_prefetch_layers=2,
            reused_cache_names=frozenset(names[:4]),
            draft_entry_names=frozenset(names[4:]),
        )
        config.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={"_layerwise_reuse_layout": layout})
        worker = make_worker(
            self,
            num_layers=4,
            num_hidden_layers=4,
            kv_cache_config=config,
            use_layerwise=True,
            cache_block_size=block_size,
            extra_config={"backend": "mooncake", "use_layerwise": True},
        )
        worker.vllm_config.speculative_config = None
        worker.m_store = MemoryRangeStore()
        arrays = [np.zeros((num_blocks, block_size * 2), dtype=np.uint8) for _ in range(buffers)]
        if native_mtp:
            arrays.append(np.zeros((num_blocks, block_size * 2), dtype=np.uint8))
            worker.vllm_config.speculative_config = SimpleNamespace(method="deepseek_mtp", num_speculative_tokens=3)
        if hybrid:
            worker.cache_coordinator = object()
            worker.token_database.store_mask = MagicMock(return_value=(None, None))
            worker.token_database.load_mask = MagicMock(return_value=(None, None))
        with (
            patch.object(KVTransferThread, "start", lambda lane: lane.ready_event.set()),
            patch.object(worker, "_align_kv_ptrs"),
        ):
            worker.register_kv_caches(
                {
                    name: (cpu_cache(arrays[-1] if native_mtp and layer == 4 else arrays[layer % buffers]),)
                    for layer, name in enumerate(names)
                }
            )
        jobs, errors = [], []

        def dispatch(lane, task):
            KVTransferThread.add_request(lane, task)

            def run():
                try:
                    with lane.test_lock:
                        lane._handle_request(lane.request_queue.get())
                except Exception as exc:
                    errors.append(exc)
                    lane._fatal_error = exc

            job = threading.Thread(target=run, daemon=True)
            jobs.append(job)
            job.start()

        for lane in (worker.kv_send_thread, worker.kv_recv_thread):
            lane.test_lock = threading.Lock()
            lane.add_request = lambda task, lane=lane: dispatch(lane, task)
        worker.kv_send_thread.add_revoke_request = lambda keys: dispatch(
            worker.kv_send_thread, _LayerRevokeTask(tuple(keys))
        )

        def finish():
            for job in jobs:
                job.join(timeout=3)
                self.assertFalse(job.is_alive(), "Scratch reuse deadlocked a transfer lane")
            worker._release_layerwise_requests_terminal(set(worker._current_layerwise_request_ids))

        self.addCleanup(finish)
        return worker, arrays, errors

    @staticmethod
    def make_metadata():
        metadata = AscendConnectorMetadata(set())
        metadata.snapshot_batch_id = uuid4().hex
        return metadata

    @staticmethod
    def request(end, *, previous=0, last=False, block_size=16, blocks=4):
        request = ReqMeta(
            "request",
            token_len_chunk=end // block_size * block_size,
            save_start_token=previous // block_size * block_size,
            save_end_token=end // block_size * block_size,
            target_token_len=end,
            block_ids=list(range(1, blocks + 1)),
            block_hashes=[f"hash-{index}".encode() for index in range(end // block_size)],
            can_save=True,
            is_last_chunk=last,
            load_spec=LoadSpec(
                previous,
                previous,
                can_load=True,
                layerwise_previous_step=True,
            )
            if previous
            else None,
        )
        return request

    def run_step(self, worker, arrays, request, previous=0):
        metadata = self.make_metadata()
        metadata.add_request(request)
        worker.prepare_layerwise_step(metadata)
        for layer in range(worker.num_layers):
            worker.wait_for_layer_load()
            rows = arrays[layer % len(arrays)][1:5].reshape(-1)
            if previous:
                np.testing.assert_array_equal(rows[: previous * 2], layer + 11)
            with attention_transfer_window():
                rows[previous * 2 : request.target_token_len * 2] = layer + 11
            worker.save_kv_layer(metadata)
        self.assertFalse(worker.m_store.open_reads)

    def test_real_shared_buffer_roundtrip_across_partial_and_aligned_chunks(self):
        for buffers in (1, 2):
            with self.subTest(buffers=buffers):
                worker, arrays, errors = self.make_ring(buffers)
                self.run_step(worker, arrays, self.request(20))
                self.run_step(worker, arrays, self.request(32, previous=20), 20)
                self.run_step(worker, arrays, self.request(48, previous=32, last=True), 32)
                self.assertFalse(errors)

    def test_shared_metadata_is_built_once_per_group(self):
        worker, arrays, _ = self.make_ring()
        self.run_step(worker, arrays, self.request(16))
        send = worker.kv_send_thread
        recv = worker.kv_recv_thread
        with (
            patch.object(send, "build_shared_data", wraps=send.build_shared_data) as save,
            patch.object(recv, "build_shared_data", wraps=recv.build_shared_data) as load,
        ):
            self.run_step(worker, arrays, self.request(32, previous=16), 16)
        self.assertEqual(save.call_count, 1)
        self.assertEqual(load.call_count, 1)

    def test_hybrid_reuses_attention_and_recurrent_groups(self):
        worker, arrays, errors = self.make_ring(hybrid=True)
        self.assertEqual(worker.prefetch_layer_map, {2: (0,), 3: (1,)})
        for end in (16, 32, 48):
            previous = end - 16
            request = self.request(end, previous=previous, last=end == 48)
            request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
            request.block_ids_by_group_np = [np.asarray(ids) for ids in request.block_ids_by_group]
            request.num_prompt_tokens = 48
            meta = self.make_metadata()
            meta.add_request(request)
            worker.prepare_layerwise_step(meta)
            for layer in range(4):
                worker.wait_for_layer_load()
                group = layer % 2
                ids = request.block_ids_by_group[group]
                if previous:
                    check_ids = ids[: previous // 16] if group == 0 else [ids[previous // 16 - 1]]
                    np.testing.assert_array_equal(arrays[0][check_ids], layer + 11)
                with attention_transfer_window():
                    arrays[0][ids[end // 16 - 1]] = layer + 11
                worker.save_kv_layer(meta)
            self.assertFalse(worker.m_store.open_reads)
        self.assertFalse(errors)

    def test_batch_put_start_is_not_per_layer_or_request(self):
        worker, _, _ = self.make_ring()
        first, second = self.request(20), self.request(20)
        second.req_id = "second"
        metadata = self.make_metadata()
        metadata.add_request(first)
        metadata.add_request(second)
        with patch.object(worker.m_store, "batch_put_start", wraps=worker.m_store.batch_put_start) as start:
            worker.prepare_layerwise_step(metadata)
        self.assertEqual(start.call_count, 1)
        self.assertEqual(len(start.call_args.args[0]), 3)  # common prefix + two private tails

    def test_missing_required_prefix_aborts_before_computation(self):
        worker, _, _ = self.make_ring()
        metadata = self.make_metadata()
        metadata.add_request(self.request(32, previous=16))
        with self.assertRaisesRegex(RuntimeError, "refusing incomplete"):
            worker.prepare_layerwise_step(metadata)
        self.assertFalse(worker.m_store.open_reads)

    def test_failed_put_start_does_not_enable_reuse(self):
        worker, _, _ = self.make_ring()
        worker.m_store.batch_put_start = lambda keys, sizes: [-1] * len(keys)
        metadata = self.make_metadata()
        metadata.add_request(self.request(16))
        with self.assertRaisesRegex(RuntimeError, "required PUT session"):
            worker.prepare_layerwise_step(metadata)

    def test_failed_range_put_stops_before_next_owner(self):
        worker, arrays, errors = self.make_ring()
        worker.m_store.batch_copy_put = lambda keys, *args: [-1] * len(keys)
        with self.assertRaisesRegex(RuntimeError, "asynchronous transfer"):
            self.run_step(worker, arrays, self.request(16))
        self.assertTrue(errors)
        self.assertFalse(worker.m_store.complete)

    def test_readmission_with_same_request_id_opens_a_fresh_snapshot(self):
        worker, arrays, _ = self.make_ring()
        request = self.request(20)
        self.run_step(worker, arrays, request)
        first_key = worker._block_key_snapshots[request.req_id][0][1].key
        self.assertIn(first_key, worker.m_store.complete)

        self.run_step(worker, arrays, self.request(20))
        new_key = worker._block_key_snapshots[request.req_id][0][1].key
        self.assertNotEqual(first_key, new_key)
        self.assertIn(new_key, worker.m_store.complete)

    def test_resident_recurrent_state_is_not_restored_from_previous_step(self):
        worker = SimpleNamespace(group_uses_align_state=[True], _reused_layers_by_group={})
        self.assertEqual(_load_entries(worker, self.request(32, previous=16), 0, [], None), [])

    def test_empty_step_has_no_sessions_or_tasks(self):
        worker, _, _ = self.make_ring()
        worker.prepare_layerwise_step(AscendConnectorMetadata(set()))
        self.assertFalse(worker.m_store.objects)
        self.assertTrue(all(not tasks for tasks in worker.layer_save_tasks + worker.layer_load_tasks))

    def test_failed_commit_is_reported_at_step_boundary(self):
        worker, arrays, errors = self.make_ring()
        worker.m_store.batch_commit = lambda keys: [-1] * len(keys)
        with self.assertRaisesRegex(RuntimeError, "asynchronous transfer"):
            self.run_step(worker, arrays, self.request(16))
        self.assertTrue(errors)
        self.assertFalse(worker.m_store.complete)

    def test_resident_final_layer_ends_load_state_at_last_actual_transfer(self):
        worker, arrays, _ = self.make_ring()
        self.run_step(worker, arrays, self.request(16))
        worker._reused_layers_by_group[0].remove(3)
        metadata = self.make_metadata()
        metadata.add_request(self.request(32, previous=16))
        worker.prepare_layerwise_step(metadata)
        self.assertFalse(worker.layer_load_tasks[3])
        self.assertTrue(worker.layer_load_tasks[2][0].final_group_layer)

    def test_resident_and_shared_layers_restore_different_request_sets(self):
        worker, arrays, errors = self.make_ring()
        self.run_step(worker, arrays, self.request(16))
        worker._reused_layers_by_group[0].remove(0)
        running = self.request(32, previous=16)
        external = self.request(32, previous=16)
        external.req_id = "external"
        external.can_save = False
        external.load_spec.layerwise_previous_step = False
        external.block_ids_by_group = [[5, 6, 7, 8]]
        external.block_ids_by_group_np = [np.asarray(external.block_ids_by_group[0])]
        metadata = self.make_metadata()
        metadata.add_request(running)
        metadata.add_request(external)
        worker.prepare_layerwise_step(metadata)

        restored = []
        for layer in range(4):
            worker.wait_for_layer_load()
            restored.append(int(arrays[0][5, 0]))
            with attention_transfer_window():
                arrays[0][2] = layer + 11
            worker.save_kv_layer(metadata)
        self.assertEqual(restored, [11, 12, 13, 14])
        self.assertFalse(errors)

    def test_kda_exact_partial_endpoint_roundtrip_at_reported_token_lengths(self):
        size = 1152
        count = 16
        worker, arrays, errors = self.make_ring(hybrid=True, block_size=size, num_blocks=2 * count + 1)
        previous = 0
        # Reproduce the reported aligned hit followed by the unaligned prompt
        # endpoint, then restore that endpoint before a subsequent step.
        endpoints = (13824, 16395, *range(16396, 16443), 17280, 17281)
        for end in endpoints:
            request = self.request(
                end,
                previous=previous,
                block_size=size,
                blocks=count,
                last=end >= 16395,
            )
            request.num_prompt_tokens = 16395
            request.block_ids_by_group = [list(range(1, count + 1)), list(range(count + 1, 2 * count + 1))]
            request.block_ids_by_group_np = [np.asarray(ids) for ids in request.block_ids_by_group]
            metadata = self.make_metadata()
            metadata.add_request(request)
            worker.prepare_layerwise_step(metadata)
            for layer in range(4):
                worker.wait_for_layer_load()
                group = layer % 2
                ids = request.block_ids_by_group[group]
                if previous:
                    selected = ids[: (previous + size - 1) // size] if group == 0 else [ids[(previous - 1) // size]]
                    np.testing.assert_array_equal(arrays[0][selected], layer + previous % 100 if group else layer + 11)
                with attention_transfer_window():
                    selected = ids[: (end + size - 1) // size] if group == 0 else [ids[(end - 1) // size]]
                    arrays[0][selected] = layer + end % 100 if group else layer + 11
                worker.save_kv_layer(metadata)
            self.assertFalse(worker.m_store.open_reads)
            previous = end
        self.assertFalse(errors)

    def test_mtp_reuses_aligned_kda_execution_snapshots(self):
        worker, arrays, errors = self.make_ring(hybrid=True, block_size=16, num_blocks=9)
        worker.vllm_config.speculative_config = SimpleNamespace(method="deepseek_mtp", num_speculative_tokens=3)
        # Both successors observe source 1's save in this step; the first
        # waiter must not consume its event before the second waiter sees it.
        worker.prefetch_layer_map[2] = (0, 1)
        previous = 0
        attention_values: dict[tuple[int, int], int] = {}
        for end in (16, 32, 45):
            request = self.request(end, previous=previous)
            request.num_prompt_tokens = 64
            request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
            request.block_ids_by_group_np = [np.asarray(ids) for ids in request.block_ids_by_group]
            metadata = self.make_metadata()
            metadata.add_request(request)
            worker.prepare_layerwise_step(metadata)
            for layer in range(4):
                worker.wait_for_layer_load()
                group = layer % 2
                ids = request.block_ids_by_group[group]
                if previous:
                    if group:
                        np.testing.assert_array_equal(arrays[0][ids[(previous - 1) // 16]], layer + previous)
                    else:
                        for index in range((previous + 15) // 16):
                            np.testing.assert_array_equal(arrays[0][ids[index]], attention_values[layer, index])
                with attention_transfer_window():
                    selected = ids[previous // 16 : (end + 15) // 16] if not group else [ids[(end - 1) // 16]]
                    arrays[0][selected] = layer + end
                    if not group:
                        for index in range(previous // 16, (end + 15) // 16):
                            attention_values[layer, index] = layer + end
                worker.save_kv_layer(metadata)
            previous = end
        self.assertFalse(errors)

    def test_hbm_hash_hit_still_restores_shared_payload(self):
        worker, arrays, errors = self.make_ring()
        self.run_step(worker, arrays, self.request(32))
        request = self.request(48, previous=32)
        request.load_spec.vllm_cached_tokens = 32
        request.load_spec.layerwise_previous_step = False
        arrays[0].fill(255)
        self.run_step(worker, arrays, request, 32)
        self.assertFalse(errors)

    def test_hbm_hit_still_prepares_a_store_load_without_new_blocks(self):
        scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
        scheduler.layerwise_offload = True
        scheduler.enable_lookup = True
        scheduler.load_async = False
        scheduler.load_specs = {}
        scheduler.cache_transfer_granularity = 16
        scheduler._floor_to_cache_transfer_granularity = lambda value: value // 16 * 16
        scheduler.use_block_key_layerwise = True
        scheduler.use_layerwise = True
        scheduler.use_eagle = False
        scheduler.cacheable_group_ids = [0]
        scheduler.original_block_size = [16]
        scheduler._get_block_key_layerwise_hit_tokens = MagicMock(return_value=32)
        request = SimpleNamespace(request_id="same-prefix", prompt_token_ids=list(range(49)), num_tokens=49)

        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 32), (0, False))
        load_spec = scheduler.load_specs[request.request_id]
        self.assertTrue(load_spec.can_load)
        self.assertEqual(load_spec.kvpool_cached_tokens, 32)
        scheduler._get_block_key_layerwise_hit_tokens.assert_called_once_with(request, 48, 32)

        request.skip_reading_external_kv = True
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
        self.assertNotIn(request.request_id, scheduler.load_specs)
        scheduler._get_block_key_layerwise_hit_tokens.assert_called_once()

    def test_full_prompt_queries_the_aligned_restart_boundary(self):
        scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
        scheduler.layerwise_offload = True
        scheduler.cache_transfer_granularity = 16
        scheduler._floor_to_cache_transfer_granularity = lambda value: value // 16 * 16
        scheduler.use_block_key_layerwise = True
        scheduler._get_block_key_layerwise_hit_tokens = MagicMock(return_value=16)
        request = SimpleNamespace(request_id="aligned-prefix", prompt_token_ids=list(range(32)), num_tokens=32)
        self.assertEqual(scheduler._lookup_external_hit_tokens(request, 0).hit_length, 16)
        scheduler._get_block_key_layerwise_hit_tokens.assert_called_once_with(request, 16, 0)
        scheduler._get_block_key_layerwise_hit_tokens.return_value = 0
        self.assertEqual(scheduler._lookup_external_hit_tokens(request, 0).hit_length, 0)

    def test_shared_kda_rejects_post_acceptance_decode_commits(self):
        worker, _, _ = self.make_ring(hybrid=True)
        worker.vllm_config.speculative_config = SimpleNamespace(method="deepseek_mtp", num_speculative_tokens=3)
        request = self.request(33)
        request.num_prompt_tokens = 32
        request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
        metadata = self.make_metadata()
        metadata.add_request(request)
        with self.assertRaisesRegex(NotImplementedError, "speculative prefill"):
            worker.prepare_layerwise_step(metadata)

    def test_unaligned_recurrent_restore_never_uses_a_later_speculative_endpoint(self):
        worker, _, _ = self.make_ring(hybrid=True)
        request = self.request(32, previous=20)
        request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
        worker._block_key_snapshots[request.req_id] = {1: {1: BlockKeySnapshot("private-1", 24)}}
        with self.assertRaisesRegex(ValueError, "exact saved snapshot endpoint"):
            _load_entries(worker, request, 1, [b"hash-0"], None)

    def test_native_mtp_prefix_is_transferred_and_committed_after_its_hook(self):
        worker, arrays, errors = self.make_ring(native_mtp=True)
        self.assertEqual(worker.num_layers, 5)
        self.assertNotIn(4, worker._reused_layers_by_group[0])
        self.assertFalse(worker._dspark_draft_layer_names)
        for end, previous, external in ((16, 0, False), (20, 16, True), (32, 20, False)):
            request = self.request(end, previous=previous)
            if external:
                request.load_spec.layerwise_previous_step = False
                request.load_spec.vllm_cached_tokens = 0
                arrays[-1].fill(0)
            metadata = self.make_metadata()
            metadata.add_request(request)
            worker.prepare_layerwise_step(metadata)
            if previous and not external:
                self.assertFalse(worker.layer_load_tasks[4])
            for layer in range(5):
                worker.wait_for_layer_load()
                rows = arrays[-1 if layer == 4 else 0][1:5].reshape(-1)
                if previous:
                    np.testing.assert_array_equal(rows[: previous * 2], layer + 11)
                with attention_transfer_window():
                    rows[previous * 2 : end * 2] = layer + 11
                worker.save_kv_layer(metadata)
                if not previous and layer == 3:
                    worker.kv_send_thread.request_queue.join()
                    self.assertFalse(worker.m_store.complete, "A target-only object omitted its native MTP payload")
            self.assertTrue(worker.m_store.complete)
        self.assertFalse(errors)

    def test_recurrent_snapshot_identity_survives_later_hash_publication(self):
        worker, _, _ = self.make_ring(hybrid=True)
        request = self.request(32, previous=16)
        request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
        # The preceding aligned page had no content hash at save time.
        worker._block_key_snapshots[request.req_id] = {1: {0: BlockKeySnapshot("private-0", 16)}}
        entries = _load_entries(worker, request, 1, [b"newly-published-hash"], None)
        self.assertEqual(entries, [("private-0", 0)])

    def test_scheduler_retains_exact_snapshot_identity_for_single_token_decode(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import (
            LayerwiseKVPoolScheduler,
        )

        tracker = RequestTracker(
            "request",
            token_len=16395,
            num_saved_tokens=13824,
            allocated_block_ids=list(range(1, 17)),
            num_prompt_tokens=16395,
        )
        hashes = [f"hash-{i}".encode() for i in range(14)]
        ReqMeta.from_request_tracker(tracker, 1152, block_hashes=hashes, save_partial_block=True)
        scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
        scheduler.layerwise_offload = True
        load = scheduler._running_load_spec(tracker, 16395)
        tracker.token_len = 16396
        next_step = ReqMeta.from_request_tracker(
            tracker, 1152, block_hashes=hashes, load_spec=load, save_partial_block=True
        )
        self.assertTrue(next_step.load_spec.layerwise_previous_step)
        self.assertEqual(next_step.target_token_len, 16396)
        self.assertEqual(next_step.load_spec.kvpool_cached_tokens, 16395)


def test_mixed_batch_restores_only_shared_bytes_for_continuation():
    # Indexer and main occupy disjoint entries of one logical remote object.
    indexer = np.full((4, 4), 11, dtype=np.uint8)
    main = np.full((4, 8), 22, dtype=np.uint8)
    db = SimpleNamespace(
        group_block_len={0: [4, 8]},
        group_block_stride={0: [4, 8]},
        group_kv_caches_base_addr={0: [indexer.ctypes.data, main.ctypes.data]},
        group_layer_cache_entry_offsets={0: [0, 2]},
    )
    builder = kv_transfer.LayerBatchBuilder(db, 12, 1)
    builder.shared_cache_entries = [False, True]
    shared = metadata.SharedBlockData(
        np.array([1, 2]),
        None,
        ["continued", "external"],
        [False, False],
        block_keys=["a", "b"],
        previous_step_rows=[True, False],
    )
    result = builder.build_addrs(shared, 0)
    assert result.all_offsets == [[4], [0, 4]]
    assert result.all_sizes == [[8], [4, 8]]
    for buffers, sizes in zip(result.all_buffers, result.all_sizes, strict=True):
        for address, size in zip(buffers, sizes, strict=True):
            ctypes.memset(address, 33, size)
    assert (indexer[1] == 11).all()  # continued resident data survives
    assert (indexer[2] == 33).all()  # external prefix restores indexer
    assert (main[1:3] == 33).all()


def test_missing_required_compressed_page_fails_closed():
    worker = SimpleNamespace(
        group_uses_align_state=[False],
        grouped_block_size=[128],
        use_eagle=False,
        _group_reuses_buffer=lambda group: True,
        _reused_layers_by_group={0: {0}},
        _block_key_snapshots={},
        _layerwise_load_snapshot_start=lambda *args: None,
    )
    request = SimpleNamespace(
        load_spec=SimpleNamespace(
            can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=128, kvpool_store_skip_tokens=None
        ),
        req_id="request",
        layerwise_request_id="incarnation",
        block_ids_by_group=[[0]],
    )
    with pytest.raises(ValueError, match="null block"):
        _load_entries(worker, request, 0, [b"hash"], None)


def test_align_state_uses_exact_snapshot_with_finer_pages():
    worker = SimpleNamespace(
        grouped_block_size=[32],
        group_uses_align_state=[True],
        cache_transfer_granularity=128,
        _reused_layers_by_group={0: {0}},
        _is_layerwise_save_owner=lambda group: True,
        _make_layerwise_full_key=lambda group, key: key,
        vllm_config=SimpleNamespace(speculative_config=None),
    )
    request = SimpleNamespace(
        req_id="request",
        layerwise_request_id="incarnation",
        target_token_len=64,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[[1, 2]],
        store_masks=None,
        load_spec=None,
    )
    snapshots = {}
    hashes = [b"a", b"b"]
    key = "offload_v1:incarnation:64:1"
    assert block_key_offload._save_entries(worker, request, SimpleNamespace(), 0, hashes, snapshots, "incarnation") == [
        ("61", 0),
        ("62", 1),
        (key, None),
    ]
    worker._block_key_snapshots = {"request": {0: snapshots}}
    request.load_spec = SimpleNamespace(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=64)
    assert _load_entries(worker, request, 0, hashes, None) == [(key, 1)]


def test_save_respects_public_mask_at_aligned_endpoint():
    worker = SimpleNamespace(
        grouped_block_size=[128],
        group_uses_align_state=[False],
        cache_transfer_granularity=128,
        _reused_layers_by_group={0: {0}},
        _is_layerwise_save_owner=lambda group: True,
        _make_layerwise_full_key=lambda group, key: key,
    )
    request = SimpleNamespace(
        target_token_len=512,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[[1, 2, 3, 4]],
        store_masks=[[True, False, False, False]],
        layerwise_request_id="incarnation",
        load_spec=None,
    )
    entries = block_key_offload._save_entries(
        worker, request, SimpleNamespace(), 0, [b"a", b"b", b"c", b"d"], {}, "incarnation"
    )
    assert entries == [(b"a".hex(), 0)]


def test_offload_save_tasks_follow_opened_keys_instead_of_public_mask():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker

    worker = object.__new__(pool_worker.LayerwiseKVPoolWorker)
    worker._is_layerwise_save_owner = lambda group: True
    worker.grouped_block_size = [128]
    worker.num_layers = 1
    worker.layer_save_tasks = [[]]
    worker.use_block_key_layerwise = worker.layerwise_offload = True
    request = SimpleNamespace(
        can_save=True,
        save_key_block_offset=3,
        save_block_keys=["offload_v1:incarnation:768:3", None],
        save_last_block_key="offload_v1:incarnation:768:5",
        partial_block_index=5,
        store_masks=[[False] * 6],
    )
    worker._process_save_for_layer_batch([request], 0)
    [task] = worker.layer_save_tasks[0]
    [block_range] = task.block_ranges
    assert (block_range.start_block, block_range.end_block, block_range.partial_block_index) == (3, 5, 5)


@pytest.mark.parametrize(
    ("offload", "target", "is_last_chunk"),
    [(True, 1024, False), (True, 1030, True), (False, 1024, True)],
)
def test_layerwise_prefill_keeps_checkpoint_for_partial_tail(monkeypatch, offload, target, is_last_chunk):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_scheduler

    monkeypatch.setattr(
        pool_scheduler,
        "ReqMeta",
        SimpleNamespace(from_request_tracker=lambda *args, **kwargs: SimpleNamespace(**kwargs)),
    )
    scheduler = SimpleNamespace(
        layerwise_offload=offload,
        _get_last_chunk_tokens_num=lambda tokens: len(tokens) // 128 * 128,
        cache_transfer_granularity=128,
        _discard_partial_chunks=True,
        enable_partial_hash_hits=False,
        original_block_size=128,
        kv_cache_group_families=(),
        hash_block_size=128,
    )
    tracker = SimpleNamespace(prefill_end_tokens=1030, token_len=target)
    meta = pool_scheduler.BaseKVPoolScheduler._build_req_meta(scheduler, tracker, [], None, [0] * 1030, False)
    assert meta.is_last_chunk is is_last_chunk


@pytest.mark.parametrize("fault", [None, "put", "commit"])
def test_publication_requires_all_layer_copies_and_failures_revoke(fault):
    sender = object.__new__(kv_transfer.KVCacheStoreLayerSendingThread)
    sender._active_put_keys = None
    sender.sync_save_events = [MagicMock(), MagicMock()]
    sender.final_layer_id = 1
    sender.raise_on_transfer_failure = True
    sender.max_transfer_blocks = 16
    sender.max_transfer_bytes = 1024
    sender._session_tracker = MagicMock()
    sender._remove_started_keys = MagicMock()
    sender._revoke_range_keys = MagicMock()
    sender._range_transfer_batches = lambda keys, buffers, sizes, offsets, *args: [(keys, buffers, sizes, offsets)]
    sender.m_store = SimpleNamespace(
        batch_copy_put=MagicMock(return_value=[-1 if fault == "put" else 0]),
        batch_commit=MagicMock(return_value=[-1 if fault == "commit" else 0]),
    )
    meta = SimpleNamespace(layer_id=0, keys=["object"], all_buffers=[[1234]], all_sizes=[[8]], all_offsets=[[0]])
    if fault == "put":
        with pytest.raises(RuntimeError, match="failed while saving"):
            sender._handle_range_request(meta, False)
        sender.m_store.batch_commit.assert_not_called()
        sender._revoke_range_keys.assert_called_once_with(["object"])
        return
    sender._handle_range_request(meta, False)
    sender.m_store.batch_commit.assert_not_called()
    sender._session_tracker.commit_put_keys.assert_not_called()
    meta.layer_id = 1
    if fault == "commit":
        with pytest.raises(RuntimeError, match="failed to publish"):
            sender._handle_range_request(meta, True)
        sender._revoke_range_keys.assert_called_once_with(["object"])
        sender._session_tracker.commit_put_keys.assert_called_once_with([])
    else:
        sender._handle_range_request(meta, True)
        sender._session_tracker.commit_put_keys.assert_called_once_with(["object"])


@pytest.mark.parametrize("save_failed", [False, True])
def test_actual_receive_handler_waits_for_source_before_overwrite(save_failed):
    events = []
    receiver = object.__new__(kv_transfer.KVCacheStoreLayerRecvingThread)
    receiver.layer_save_finished_events = [threading.Event(), threading.Event()]
    receiver.layer_load_finished_events = [threading.Event(), threading.Event()]
    receiver.sync_save_events = [MagicMock(), MagicMock()]
    receiver._active_load_indices = None
    receiver._group_load_indices = {}
    receiver._load_abort_event = threading.Event()
    receiver._mark_invalid_transfer_task_blocks = MagicMock()
    receiver.request_queue = MagicMock()
    receiver.get_event = threading.Event()
    receiver.external_slot_release_waiter = None
    started_wait = threading.Event()

    def wait_for_event(event, *args):
        started_wait.set()
        return event.wait(timeout=2)

    receiver._wait_for_event = wait_for_event
    receiver.sync_save_events[0].synchronize.side_effect = lambda: events.append("slot_release")

    def check_failure():
        if save_failed:
            raise RuntimeError("source PUT failed")

    receiver.save_failure_checker = check_failure
    shared = SimpleNamespace()
    meta = metadata.LayerRangeReqMeta([], 1, [], [], [], [], [])
    receiver.group_builders = [SimpleNamespace(build_addrs=lambda *args: meta)]
    receiver._handle_range_request = lambda *args: events.append("actual_write")
    task = SimpleNamespace(shared_block_data=shared, group_id=0, layer_idx_in_group=0, final_group_layer=True)
    data = SimpleNamespace(
        layer_id=1, wait_for_save_layers=(0,), load_gate=None, compute_boundary=None, transfer_tasks=[task]
    )
    failures = []

    def run():
        try:
            receiver._handle_range_layer_task(data)
        except RuntimeError as error:
            failures.append(str(error))

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert started_wait.wait(timeout=2)
        assert not receiver.layer_load_finished_events[1].is_set()
        assert "actual_write" not in events
        receiver.layer_save_finished_events[0].set()
        thread.join(timeout=2)
        assert not thread.is_alive()
        if save_failed:
            assert failures == ["source PUT failed"]
            assert "actual_write" not in events
            assert receiver._load_abort_event.is_set()
        else:
            assert not failures
            assert events.index("slot_release") < events.index("actual_write")
    finally:
        receiver.layer_save_finished_events[0].set()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    ("endpoint", "size", "hash_lag"),
    [
        (4096, 128, 0),
        (4097, 4096, 0),
        (8193, 128, 2),
        (122798, 128, 0),
    ],
)
def test_transfer_suffix_snapshots_match_next_step_keys(endpoint, size, hash_lag):
    total = (endpoint + size - 1) // size
    hashes = [str(i).encode() for i in range(max(0, endpoint // size - hash_lag))]
    transfer = 4096
    worker = SimpleNamespace(
        grouped_block_size=[size],
        group_uses_align_state=[False],
        cache_transfer_granularity=transfer,
        _reused_layers_by_group={0: {0}},
        _is_layerwise_save_owner=lambda group: True,
        _make_layerwise_full_key=lambda group, key: key,
    )
    request = SimpleNamespace(
        target_token_len=endpoint,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[list(range(1, total + 1))],
        store_masks=None,
        req_id="request",
        layerwise_request_id="incarnation",
        load_spec=SimpleNamespace(
            can_load=True,
            layerwise_previous_step=True,
            kvpool_cached_tokens=endpoint,
            kvpool_store_skip_tokens=None,
            layerwise_snapshot_end_token=endpoint,
        ),
    )
    saved = block_key_offload._save_entries(worker, request, SimpleNamespace(), 0, hashes, {}, "incarnation")
    worker._block_key_snapshots = {
        "request": {
            0: {
                total - 1 if slot is None else slot: BlockKeySnapshot(key, endpoint)
                for key, slot in saved
                if "offload_v1:" in key
            }
        }
    }
    # Hashes arriving on the next scheduler step must not change which
    # namespace the preceding save used.
    for restore_hashes in (hashes, hashes + [b"new"] * 8):
        loaded = _load_entries(worker, request, 0, restore_hashes, None)
        expected = [(key, total - 1 if slot is None else slot) for key, slot in saved]
        assert loaded == expected
    if endpoint == 122798 and size == 128 and not hash_lag:
        assert sum("offload_v1:" in key and slot is not None for key, slot in saved) == 31
        assert sum("offload_v1:" in key for key, _ in saved) == 32
