# SPDX-License-Identifier: Apache-2.0
"""Mooncake layerwise offload tests for sliding-window cache components."""

from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import (
    cache_planner,
    layerwise_cache_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import block_key_offload
from vllm_ascend.models.deepseek_v4 import cache_reuse


@dataclass(frozen=True)
class Spec:
    block_size: int = 128
    head_size: int = 8
    dtype: str = "bf16"
    tokens_per_state: int = 4
    model_version: str = "deepseek_v4"
    sliding_window: int | None = None

    @property
    def page_size_bytes(self):
        return self.block_size // self.tokens_per_state * self.head_size * 2


@dataclass
class Uniform:
    kv_cache_specs: dict


@dataclass
class Tensor:
    size: int
    layers: list
    offset: int = 0
    layer_stride: int = 0
    block_stride: int = 0
    host_resident: bool = False


@dataclass
class Cache:
    num_blocks: int
    kv_cache_tensors: list
    kv_cache_groups: list


@pytest.fixture
def make_plan(monkeypatch):
    monkeypatch.setattr(cache_planner, "resolve_obj_by_qualname", lambda _: {Spec: True})
    monkeypatch.setattr(layerwise_cache_layout, "UniformTypeKVCacheSpecs", Uniform)
    monkeypatch.setattr(cache_reuse, "UniformTypeKVCacheSpecs", Uniform)
    monkeypatch.setattr(layerwise_cache_layout, "get_dtype_size", lambda dtype: 2)
    monkeypatch.setattr(cache_planner, "round_up", lambda size, alignment: -(-size // alignment) * alignment)

    def build(config, groups, num_blocks):
        # Exercise grouped descriptors with nonzero offsets and layer strides.
        buckets = []
        for group in groups:
            by_stride = defaultdict(list)
            for name in group.layer_names:
                by_stride[group.kv_cache_spec.kv_cache_specs[name].page_size_bytes].append(name)
            buckets.extend(sorted(by_stride.items()))
        backing_size = sum(num_blocks * stride * len(names) for stride, names in buckets)
        tensors = []
        offset = 0
        for stride, names in buckets:
            layer_stride = num_blocks * stride
            tensors.append(Tensor(backing_size, names, offset, layer_stride, stride))
            offset += layer_stride * len(names)
        native = Cache(num_blocks, tensors, groups)
        layout = cache_planner.plan_layerwise_cache_reuse(native, config)
        native.layerwise_reuse_layout = layout
        if layout is not None:
            native.kv_cache_tensors = list(layout.kv_cache_tensors)
            native.kv_transfer_config = NS(kv_connector_extra_config={"_layerwise_reuse_layout": layout})
        return native

    return build


def configuration(buffers=2):
    return NS(
        kv_transfer_config=NS(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config=dict(
                use_layerwise=True, layerwise_num_shared_buffers=buffers, layerwise_independent_layers=[0, 1]
            ),
        ),
        model_config=NS(
            hf_text_config=NS(model_type="deepseek_v4"),
            get_num_layers=lambda parallel: 43,
            get_total_num_hidden_layers=lambda: 43,
            enforce_eager=True,
        ),
        parallel_config=NS(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=NS(prefix_cache_retention_interval=None, num_gpu_blocks_override=None),
        scheduler_config=NS(async_scheduling=False),
        speculative_config=None,
    )


def groups():
    # Full-history group intentionally mixes shared main and resident indexer.
    full, auxiliary = {}, {}
    for layer in range(43):
        prefix = f"model.layers.{layer}.self_attn"
        auxiliary[prefix + ".swa_cache"] = Spec(16, tokens_per_state=1, sliding_window=128)
        if layer < 2:
            continue
        ratio = 4 if layer % 2 == 0 else 128
        full[prefix] = Spec(32 * ratio, tokens_per_state=ratio)
        auxiliary[prefix + ".compressor.state_cache"] = Spec(2, tokens_per_state=1, sliding_window=2)
        if ratio == 4:
            full[prefix + ".indexer.k_cache"] = Spec(128, head_size=4)
            auxiliary[prefix + ".indexer.compressor.state_cache"] = Spec(2, tokens_per_state=1, sliding_window=2)
    return [NS(layer_names=list(specs), kv_cache_spec=Uniform(specs)) for specs in (full, auxiliary)]


@pytest.mark.parametrize("buffers", [1, 2, 3, 4])
def test_component_slots_and_physical_capacity(make_plan, buffers):
    gs = groups()
    plan = make_plan(configuration(buffers), gs, 7)
    layout = plan.layerwise_reuse_layout
    assert layout.independent_layers == [0, 1]
    assert layout.has_layer_reuse
    assert plan.block_key_prefill_windows == {1: 128}
    assert any(len(sources) > 1 for sources in layout.prefetch_layer_map.values())
    for layer, sources in layout.prefetch_layer_map.items():
        assert all(source < layer for source in sources)
    owners = {name: index for index, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    assert len(owners) == sum(len(group.layer_names) for group in gs)
    for suffix in (".self_attn", ".swa_cache", ".indexer.k_cache", ".compressor.state_cache"):
        assert any(name.endswith(suffix) for name in plan.layerwise_reuse_layout.reused_cache_names)
    assert all(layout.cache_layer_indices[name] >= 2 for name in plan.layerwise_reuse_layout.reused_cache_names)
    for group in gs:
        seen = set()
        for name in group.layer_names:
            key = (owners[name], layout.cache_layer_indices[name])
            assert key not in seen
            seen.add(key)
    probe = make_plan(configuration(buffers), gs, 1)
    assert {t.size for t in plan.kv_cache_tensors} == {7 * probe.kv_cache_tensors[0].size}
    resident_config = configuration()
    resident_config.kv_transfer_config.kv_connector_extra_config["layerwise_independent_layers"] = "all"
    resident = make_plan(resident_config, gs, 1)
    assert probe.kv_cache_tensors[0].size < resident.kv_cache_tensors[0].size


def test_dspark_draft_is_excluded_from_rotation(make_plan):
    config = configuration()
    config.speculative_config = NS(method="dspark")
    cache_groups = groups()
    draft = "model.layers.43.self_attn"
    cache_groups[0].layer_names.append(draft)
    cache_groups[0].kv_cache_spec.kv_cache_specs[draft] = Spec()
    plan = make_plan(config, cache_groups, 7)
    assert plan.layerwise_reuse_layout.draft_entry_names == frozenset({draft})
    assert draft not in plan.layerwise_reuse_layout.reused_cache_names
    assert 43 not in plan.layerwise_reuse_layout.prefetch_layer_map


def test_mrv2_allocates_the_exact_plan(make_plan, monkeypatch):
    plan = make_plan(configuration(), groups(), 3)
    specs = {name: g.kv_cache_spec.kv_cache_specs[name] for g in groups() for name in g.layer_names}
    allocations = []

    def allocate(size, alignment, device):
        backing = MagicMock()
        backing.__getitem__.side_effect = lambda view: NS(byte_range=(view.start, view.stop))
        allocations.append((size, backing))
        return backing

    from vllm_ascend.worker.v2 import attn_utils

    monkeypatch.setattr(attn_utils, "get_current_vllm_config", configuration)
    monkeypatch.setattr(attn_utils, "KVPPConfig", NS(from_vllm_config=lambda config: NS(size=1)))
    monkeypatch.setattr(attn_utils, "_get_layer_kv_cache_specs", lambda config: specs)
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    result = attn_utils._allocate_kv_cache(plan, {}, "cpu")
    assert len(allocations) == 1
    assert allocations[0][0] == plan.kv_cache_tensors[0].size
    assert len({tensor.offset for tensor in plan.kv_cache_tensors}) == len(plan.kv_cache_tensors)
    for tensor in plan.kv_cache_tensors:
        view = result[tensor.layers[0]]
        assert view.byte_range == (tensor.offset, tensor.offset + plan.num_blocks * tensor.block_stride)
        assert all(result[name] is view for name in tensor.layers)


def make_shared_window_worker(page_tokens, *, window, transfer_granularity=None):
    return NS(
        grouped_block_size=[page_tokens],
        group_uses_align_state=[False],
        cache_transfer_granularity=page_tokens if transfer_granularity is None else transfer_granularity,
        kv_cache_config=NS(block_key_prefill_windows={0: window}),
        _reused_layers_by_group={0: {0}},
        _block_key_snapshots={},
        _is_layerwise_save_owner=lambda group: True,
        _make_layerwise_full_key=lambda group, key: key,
    )


def test_window_continuation_restores_live_pages_only():
    worker = make_shared_window_worker(128, window=256)
    request = NS(
        load_spec=NS(
            can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=256, kvpool_store_skip_tokens=None
        ),
        req_id="request",
        layerwise_request_id="incarnation",
        block_ids_by_group=[[0, 7]],
    )
    entries = block_key_offload._load_entries(worker, request, 0, [b"evicted", b"live"], [True, False])
    assert entries == []
    worker._offload_active_pages = {("request", 0): (256, {1: "committed-private-page"})}
    assert block_key_offload._load_entries(worker, request, 0, [], None) == [("committed-private-page", 1)]
    worker._offload_active_pages[("request", 0)] = (128, {1: "stale"})
    with pytest.raises(ValueError, match="no committed version"):
        block_key_offload._load_entries(worker, request, 0, [], None)


def test_mtp_prefill_uses_same_window_for_save_and_continuation():
    window_start = block_key_offload._continuation_window_start
    worker = NS(kv_cache_config=NS(block_key_prefill_windows={4: 8}))
    saved = NS(target_token_len=114688, num_prompt_tokens=118046)
    resumed = NS(target_token_len=118046, num_prompt_tokens=118046)
    assert window_start(worker, 4, 114688, 2, saved) == 57340
    assert window_start(worker, 4, 114688, 2, resumed) == 57340
    assert window_start(worker, 0, 114688, 128, resumed) is None
    resumed.target_token_len += 1
    assert window_start(worker, 4, 114688, 2, resumed) is None


def test_untrimmed_shared_window_skips_masked_public_page():
    worker = make_shared_window_worker(128, window=256)
    request = NS(
        req_id="request",
        layerwise_request_id="incarnation",
        target_token_len=384,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[[1, 0, 3]],
        store_masks=[[False, False, True]],
        load_spec=NS(
            can_load=True,
            layerwise_previous_step=True,
            kvpool_cached_tokens=384,
            kvpool_store_skip_tokens=None,
        ),
    )
    hashes = [b"a", b"b", b"c"]
    saved = block_key_offload._save_entries(worker, request, NS(), 0, hashes, {}, "incarnation")
    assert saved == [(b"c".hex(), 2)]
    worker._offload_active_pages = {("request", 0): (384, {index: key for key, index in saved})}
    assert block_key_offload._load_entries(worker, request, 0, hashes, request.store_masks[0]) == saved


def test_aligned_prefill_saves_live_window_outside_public_store_mask():
    worker = make_shared_window_worker(32, window=128, transfer_granularity=4096)
    request = NS(
        req_id="request",
        layerwise_request_id="incarnation",
        target_token_len=8192,
        num_prompt_tokens=17192,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[[0] * 251 + [320, 321, 322, 323, 324]],
        store_masks=[[False] * 255 + [True]],
        load_spec=None,
    )
    hashes = [index.to_bytes(2, "big") for index in range(256)]
    snapshots = {}
    view = NS()
    saved = block_key_offload._save_entries(worker, request, view, 0, hashes, snapshots, "incarnation")
    assert view.partial_block_index is None
    assert set(snapshots) == {252, 253, 254}
    assert saved == [*((snapshots[index].key, index) for index in range(252, 255)), (hashes[255].hex(), 255)]

    worker._offload_active_pages = {("request", 0): (8192, {index: key for key, index in saved})}
    request.target_token_len = 16384
    request.load_spec = NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=8192)
    assert block_key_offload._load_entries(worker, request, 0, hashes, [False] * 252 + [True] * 4) == saved


@pytest.mark.parametrize("page_tokens", [2, 4])
@pytest.mark.parametrize("last_chunk", [False, True])
def test_window_save_bounds_private_suffix_at_clamp_and_final_chunk(page_tokens, last_chunk):
    worker = make_shared_window_worker(page_tokens, window=8, transfer_granularity=4096)
    endpoint = 6145
    complete_pages = endpoint // page_tokens
    first_live_page = (endpoint - 8 + 1) // page_tokens
    hit_pages = 4096 // page_tokens
    request = NS(
        req_id="request",
        target_token_len=endpoint,
        num_prompt_tokens=endpoint if last_chunk else 8192,
        is_last_chunk=last_chunk,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[list(range(1, complete_pages + 2))],
        store_masks=[[True] * hit_pages + [False] * (complete_pages + 1 - hit_pages)],
        load_spec=None
        if last_chunk
        else NS(
            layerwise_previous_step=False,
            clamp_save_start=lambda start, size: max(start, 4096 // size),
        ),
    )
    hashes = [index.to_bytes(2, "big") for index in range(hit_pages + 1)]
    snapshots = {}
    view = NS()
    saved = block_key_offload._save_entries(worker, request, view, 0, hashes, snapshots, "scope")

    expected_public = [] if not last_chunk else [(key.hex(), index) for index, key in enumerate(hashes[:hit_pages])]
    assert view.save_key_block_offset == (0 if last_chunk else hit_pages)
    assert view.partial_block_index == complete_pages
    assert set(snapshots) == set(range(first_live_page, complete_pages + 1))
    assert saved == expected_public + [
        (snapshots[index].key, index - view.save_key_block_offset) for index in range(first_live_page, complete_pages)
    ] + [(snapshots[complete_pages].key, None)]

    if not last_chunk:
        worker._offload_active_pages = {
            ("request", 0): (endpoint, {index: snapshot.key for index, snapshot in snapshots.items()})
        }
        request.target_token_len = request.num_prompt_tokens
        request.load_spec = NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=endpoint)
        assert block_key_offload._load_entries(worker, request, 0, hashes, request.store_masks[0]) == [
            (snapshots[index].key, index) for index in range(first_live_page, complete_pages + 1)
        ]


@pytest.mark.parametrize(("has_connector", "shared"), [(False, False), (True, False), (True, True)])
def test_swa_save_callback_uses_registered_name_for_shared_cache(monkeypatch, has_connector, shared):
    swa = "model.layers.0.self_attn.swa_cache"
    attn = "model.layers.0.self_attn.attn"
    layout = NS(reused_cache_names={swa} if shared else set())
    config = NS(kv_transfer_config=NS(kv_connector_extra_config={"_layerwise_reuse_layout": layout}))
    connector = MagicMock(return_value=NS(_kv_cache_config=config))
    monkeypatch.setattr(cache_reuse, "is_v1_kv_transfer_group", lambda: has_connector)
    monkeypatch.setattr(cache_reuse, "get_kv_transfer_group", connector)
    assert cache_reuse.get_swa_save_layer_name(attn, swa) == (swa if shared else attn)
    if not has_connector:
        connector.assert_not_called()


def test_window_push_uses_live_group_blocks_and_skips_null_pages():
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import push_worker

    worker = object.__new__(push_worker.MooncakePushConnectorWorker)
    worker._get_layer_dcp_sizes = lambda *args: (1, 1)
    worker._layer_indices = {"component": 0}
    worker.layer_name_to_spec_index = {"component": 0}
    worker.kv_cache_specs = [NS(sliding_window=8)]
    worker.transfer_metadata = NS(
        group_indices=[1], block_size_scales=[[1]], layer_block_sizes=[4], cp_kv_cache_interleave_size=1
    )
    peer = NS(
        layer_names=["component"],
        group_indices=[0],
        block_size_scales=[[1]],
        layer_block_sizes=[4],
        cp_kv_cache_interleave_size=1,
    )
    destination = NS(
        transfer_params=dict(
            num_computed_tokens=0,
            num_external_tokens=11,
            consumer_rank=(0, 0, 0),
            block_ids=((0, 7, 8),),
        ),
        sent_tokens={},
        metadata_future=NS(result=lambda: NS(metadata_by_pp_rank=[peer], pcp_size=1)),
    )
    state = NS(
        metadata=NS(num_prompt_tokens=11, local_block_ids=((99,), (0, 3, 4))),
        available_layers={"component": (9, "event")},
    )
    assert worker._build_layer_transfer_request("r", state, destination, "component") is None
    state.available_layers["component"] = 11, "event"
    transfer, event = worker._build_layer_transfer_request("r", state, destination, "component")
    expected = push_worker.LayerTransferRequest("r", (3, 4), (7, 8), 3, 11)
    assert transfer == expected
    assert event == "event"
