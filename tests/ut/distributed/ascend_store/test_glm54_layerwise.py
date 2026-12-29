# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from tests.ut.models.test_glm54_cache_config import make_builder, make_config, make_layer_configs, make_specs
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import (
    get_dcp_sharded_group_ids,
    validate_stacked_cp_topology,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import (
    supports_mixed_dcp_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler


def _glm54_indexer_plan(dcp_size):
    config = make_config()
    config.parallel_config.decode_context_parallel_size = dcp_size
    config.kv_transfer_config = None
    builder = make_builder(config)
    layers = make_layer_configs(make_specs(layers=2, loop_layers=(1,)))
    groups = builder.get_kv_cache_groups(config, layers)
    return builder.get_kv_cache_config_from_groups(config, groups, num_blocks=8)


def test_stacked_cp_topology():
    validate_stacked_cp_topology(2, 4, 4)
    validate_stacked_cp_topology(2, 4, 8)
    with pytest.raises(ValueError, match="Stacked DCP must span"):
        validate_stacked_cp_topology(2, 4, 2)


def test_dcp_sharded_groups_exclude_replicas_and_pcp_shards():
    groups = [NS(dcp_sharded=flag) for flag in (True, False, True)]
    assert get_dcp_sharded_group_ids(groups, set()) == {0, 2}
    assert get_dcp_sharded_group_ids(groups, {0}) == {2}
    assert get_dcp_sharded_group_ids(groups, {0, 2}) == set()


def test_mixed_dcp_requires_complete_window_dependencies():
    owner = NS(
        manager_cls=FullAttentionManager,
        layer_names=["main"],
        source_layers={"w1": "main", "w2": "main"},
        block_size=128,
        dcp_sharded=True,
    )
    windows = [
        NS(manager_cls=SlidingWindowManager, layer_names=[name], block_size=128, dcp_sharded=False)
        for name in ("w1", "w2")
    ]
    plan = NS(kv_cache_groups=[windows[0], owner, windows[1]])
    config = NS(
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=8,
            decode_context_parallel_size=8,
        ),
        kv_transfer_config=NS(kv_role="kv_producer", kv_connector_extra_config={}),
    )
    sizes = [128, 1024, 128]
    assert supports_mixed_dcp_layout(config, plan, sizes)
    windows[0].dcp_sharded = True
    assert not supports_mixed_dcp_layout(config, plan, [1024, 1024, 128])
    windows[0].dcp_sharded = False
    for sources in ({}, {"w1": "main"}, {"w1": "main", "w2": "missing"}):
        owner.source_layers = sources
        assert not supports_mixed_dcp_layout(config, plan, sizes)


def test_glm54_mixed_cp_is_limited_to_native_prefill():
    plan = _glm54_indexer_plan(8)
    parallel = NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                  prefill_context_parallel_size=8, decode_context_parallel_size=8)
    transfer = NS(kv_role="kv_producer", kv_connector_extra_config={})
    config = NS(parallel_config=parallel, kv_transfer_config=transfer)
    assert supports_mixed_dcp_layout(config, plan, [1024, 128])
    assert not supports_mixed_dcp_layout(config, plan, [1024, 1024])
    transfer.kv_role = "kv_consumer"
    assert not supports_mixed_dcp_layout(config, plan, [1024, 128])
    transfer.kv_role = "kv_producer"
    transfer.kv_connector_extra_config["layerwise_num_shared_buffers"] = 2
    assert not supports_mixed_dcp_layout(config, plan, [1024, 128])


@pytest.mark.parametrize("pcp_size,dcp_size", [(1, 1), (8, 1), (8, 8)])
def test_mooncake_glm54_prefix_requires_only_remote_main_shards_and_live_window(monkeypatch, pcp_size, dcp_size):
    plan = _glm54_indexer_plan(dcp_size)
    owner = TestCase()
    try:
        worker = make_worker(
            owner,
            use_layerwise=True,
            use_mla=True,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            cache_block_size=128,
            kv_cache_config=plan,
            extra_config={"backend": "mooncake", "use_layerwise": True, "load_async": False},
        )
        monkeypatch.setattr(MooncakeBackend, "create_scheduler_client", Mock())
        scheduler = LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
        assert worker.group_tp_replication_factors == (pcp_size // dcp_size, pcp_size)
        assert scheduler.grouped_block_size == worker.grouped_block_size == [128 * dcp_size, 128]
        span = 128 * dcp_size
        hashes = [f"h{i}".encode() for i in range(2 * dcp_size)]
        request = NS(request_id="prefix", block_hashes=hashes)
        main, window = [scheduler._make_layerwise_hit_check_keys(group, hashes[-1].hex()) for group in range(2)]
        assert len(set(main)) == dcp_size
        assert window == [worker._make_layerwise_full_key(1, hashes[-1].hex())]
        assert main[0] == worker._make_layerwise_full_key(0, hashes[-1].hex())
        readable = set(main + window)
        scheduler.store_scheduler.exists.side_effect = lambda keys: [key in readable for key in keys]

        # The first main block is resident in HBM only. The pool holds the
        # second block and the last window page, with no historical SWA pages.
        lookup = scheduler._get_block_key_layerwise_hit_tokens
        assert lookup(request, 2 * span, 0) == 0
        assert lookup(request, 2 * span, span) == 2 * span
        for missing in (main[-1], window[0]):
            readable.remove(missing)
            assert lookup(request, 2 * span, span) <= span
            readable.add(missing)
    finally:
        owner.doCleanups()
