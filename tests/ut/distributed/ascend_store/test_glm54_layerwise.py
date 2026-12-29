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
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import get_dcp_sharded_group_ids
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import (
    validate_dcp_groups,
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


def test_dcp_sharded_groups_exclude_replicas_and_pcp_shards():
    groups = [NS(dcp_sharded=flag) for flag in (True, False, True)]
    assert get_dcp_sharded_group_ids(groups, set()) == {0, 2}
    assert get_dcp_sharded_group_ids(groups, {0}) == {2}
    assert get_dcp_sharded_group_ids(groups, {0, 2}) == set()


def test_mixed_dcp_uses_group_properties_without_layer_bindings():
    def group(manager, sharded):
        return NS(manager_cls=manager, block_size=128, dcp_sharded=sharded, prefix_cacheable=True)

    groups = [
        group(SlidingWindowManager, False),
        group(FullAttentionManager, True),
        group(SlidingWindowManager, False),
        group(FullAttentionManager, True),
    ]
    plan = NS(kv_cache_groups=groups)
    sizes = [128, 1024, 128, 1024]
    validate_dcp_groups(plan, sizes, allow_replicated_windows=True)
    groups[0].dcp_sharded = True
    with pytest.raises(ValueError, match="replicated windows"):
        validate_dcp_groups(plan, [1024, 1024, 128, 1024], allow_replicated_windows=True)
    groups[0].dcp_sharded = False
    groups[1].block_size = 72
    with pytest.raises(ValueError, match="multiple"):
        validate_dcp_groups(plan, [128, 576, 128, 1024], allow_replicated_windows=True)
    groups[1].prefix_cacheable = False
    groups[1].dcp_sharded = False
    validate_dcp_groups(plan, [128, 72, 128, 1024], allow_replicated_windows=True)


@pytest.mark.parametrize("role,buffers", [("kv_consumer", None), ("kv_producer", 2)])
def test_glm54_mixed_cp_is_limited_to_native_prefill(role, buffers):
    config = make_config()
    config.parallel_config.prefill_context_parallel_size = 8
    config.parallel_config.decode_context_parallel_size = 8
    config.kv_transfer_config = NS(kv_role=role, kv_connector_extra_config={"layerwise_num_shared_buffers": buffers})
    with pytest.raises(ValueError, match="replicated windows"):
        MooncakeBackend.bind_layerwise_keys(
            vllm_config=config,
            kv_cache_config=_glm54_indexer_plan(8),
            model_name="glm54",
            use_hybrid=True,
            grouped_block_size=[1024, 128],
        )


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
