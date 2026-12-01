# SPDX-License-Identifier: Apache-2.0
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import block_key_offload


@pytest.mark.parametrize("key", ["public", "offload_v1:private"], ids=["public", "private"])
def test_put_conflict_leaves_key_unowned(key):
    worker = NS(
        _filter_pool_existing_keys=Mock(side_effect=list),
        _layerwise_key_batches=lambda keys: [keys],
        m_store=NS(batch_put_start=Mock(return_value=[-705])),
        _put_started_keys=set(),
        _put_started_keys_lock=threading.Lock(),
        _queue_layerwise_revoke_keys=Mock(),
    )
    request = NS(save_block_keys=[None])
    block_key_offload._open_puts(worker, [(request, key, 0, 128)])

    worker.m_store.batch_put_start.assert_called_once_with([key], [128])
    worker._filter_pool_existing_keys.assert_called_once_with([key])
    assert request.save_block_keys == [None]
    assert not worker._put_started_keys
    worker._queue_layerwise_revoke_keys.assert_not_called()


def test_put_rejection_revokes_only_owned_sessions():
    calls = []

    def put(keys, sizes):
        calls.append(keys)
        return [0, -705, -1]

    worker = NS(
        _filter_pool_existing_keys=lambda keys: list(keys),
        _layerwise_key_batches=lambda keys: [keys],
        m_store=NS(batch_put_start=put),
        _put_started_keys=set(),
        _put_started_keys_lock=threading.Lock(),
        _queue_layerwise_revoke_keys=Mock(),
    )
    request = NS(req_id="r", layerwise_request_id="inc", target_token_len=128, save_block_keys=[None, None, None])
    with pytest.raises(RuntimeError):
        block_key_offload._open_puts(
            worker, [(request, "owned", 0, 128), (request, "competing", 1, 128), (request, "failed", 2, 128)]
        )
    assert calls == [["owned", "competing", "failed"]]
    revoked = {key for call in worker._queue_layerwise_revoke_keys.call_args_list for key in call.args[0]}
    assert revoked == {"owned"}


@pytest.mark.parametrize("window", [False, True])
def test_continuation_keeps_public_key_after_conflict(window):
    windows = {0: 128} if window else {}
    worker = NS(
        _layer_load_aborted=threading.Event(),
        _block_key_snapshots={},
        _reused_layers_by_group={0: [0]},
        _is_layerwise_save_owner=lambda group: True,
        _make_layerwise_full_key=lambda group, key: key,
        _compute_reachable_load_masks=lambda request, aligned: None,
        _open_layerwise_get_sessions=Mock(),
        _check_hybrid_load_errors=Mock(),
        _filter_pool_existing_keys=list,
        _layerwise_key_batches=lambda keys: [keys] if keys else [],
        m_store=NS(batch_put_start=Mock(return_value=[-705])),
        _put_started_keys=set(),
        _put_started_keys_lock=threading.Lock(),
        _queue_layerwise_revoke_keys=Mock(),
        cacheable_group_ids=[0],
        cache_transfer_granularity=128,
        grouped_block_size=[128],
        hash_block_size=128,
        group_uses_align_state=[False],
        group_block_len=[[128]],
        kv_cache_config=NS(block_key_prefill_windows=windows),
    )
    request = NS(
        req_id="r",
        layerwise_request_id="inc",
        is_last_chunk=False,
        load_spec=None,
        target_token_len=128,
        num_prompt_tokens=256,
        can_save=True,
        save_start_token=0,
        block_hashes=[b"a"],
        block_ids_by_group=[[1]],
        store_masks=None,
    )
    groups = block_key_offload.prepare_offload_sessions(worker, [request], "batch")
    worker.m_store.batch_put_start.assert_called_once_with(["61"], [128])
    assert groups[0][0].save_block_keys == []
    assert worker._block_key_snapshots == {"r": {0: {}}}
    if window:
        assert worker._offload_pending_pages == {("r", 0): (128, {0: "61"})}
        worker._offload_active_pages = worker._offload_pending_pages

    request.target_token_len = 256
    request.load_spec = NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=128)
    assert block_key_offload._load_entries(worker, request, 0, [b"a"], None) == [("61", 0)]
    request.load_spec.layerwise_previous_step = False
    assert block_key_offload._load_entries(worker, request, 0, [b"a"], None) == [("61", 0)]
