# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TP request compaction in OmniScheduler.recv_scheduler_messages."""

from __future__ import annotations

import pickle
import queue
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling import omni_scheduler
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler


class RecvSchedulerStub:
    recv_scheduler_messages = OmniScheduler.recv_scheduler_messages
    drain_local_inbox = OmniScheduler.drain_local_inbox

    def __init__(self, *, tp_size: int, is_entry_rank: bool, rank: int = 0) -> None:
        self.tp_size = tp_size
        self.is_entry_rank = is_entry_rank
        self.idle_wait_message: IncomingMessage | None = None
        self.inbox: queue.Queue[IncomingMessage] = queue.Queue()
        self.tp_group = SimpleNamespace(rank=rank, ranks=list(range(tp_size)))
        self.tp_cpu_group = object()


def build_relay_views(
    tensors: list[torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Pack tensors into one uint8 buffer and restore slice/view/reshape CPU views."""
    chunks: list[torch.Tensor] = []
    entries: list[tuple[int, int, torch.dtype, torch.Size]] = []
    offset = 0
    for tensor in tensors:
        flat = tensor.contiguous().reshape(-1).view(torch.uint8)
        alignment = max(tensor.element_size(), 1)
        padding = (-offset) % alignment
        if padding:
            chunks.append(torch.zeros(padding, dtype=torch.uint8))
            offset += padding
        chunks.append(flat)
        entries.append((offset, flat.numel(), tensor.dtype, tensor.shape))
        offset += flat.numel()
    transfer_buffer = torch.cat(chunks)
    views = [
        transfer_buffer[start : start + size].view(dtype).reshape(shape).cpu()
        for start, size, dtype, shape in entries
    ]
    return transfer_buffer, views


def make_image_request_views() -> tuple[torch.Tensor, list[torch.Tensor]]:
    feature_shape = (128, 256)
    source_tensors = [
        torch.randn(feature_shape, dtype=torch.float32).to(torch.bfloat16)
        for _ in range(4)
    ]
    source_tensors.append(torch.tensor([[1, 28, 64]], dtype=torch.int64))
    source_tensors.append(torch.tensor([128], dtype=torch.int64))
    return build_relay_views(source_tensors)


def test_tp_entry_rank_compacts_relay_views_before_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer_buffer, views = make_image_request_views()
    original_payload = StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs="describe image"),
        data={
            "image_embeds": views[0],
            "deepstack_embeds": [views[1], views[2], views[3]],
            "image_grid_thw": views[4],
            "token_counts": (views[5],),
        },
    )
    original_message = IncomingMessage(
        request_id="req-1",
        type="new_request",
        data=original_payload,
        generation=3,
    )
    uncompacted_pickle_bytes = len(pickle.dumps([original_message]))

    captured: dict[str, object] = {}

    def fake_broadcast(
        data: list[IncomingMessage],
        rank: int,
        dist_group: object,
        src: int = 0,
    ) -> list[IncomingMessage]:
        serialized = pickle.dumps(data)
        captured["rank"] = rank
        captured["dist_group"] = dist_group
        captured["src"] = src
        captured["pickle_bytes"] = len(serialized)
        captured["unpickled"] = pickle.loads(serialized)
        return data

    monkeypatch.setattr(omni_scheduler, "broadcast_pyobj", fake_broadcast)

    scheduler = RecvSchedulerStub(tp_size=2, is_entry_rank=True, rank=0)
    scheduler.inbox.put(original_message)

    returned_messages = scheduler.recv_scheduler_messages()

    assert captured["rank"] == 0
    assert captured["src"] == 0
    assert captured["dist_group"] is scheduler.tp_cpu_group

    broadcast_pickle_bytes = captured["pickle_bytes"]
    assert isinstance(broadcast_pickle_bytes, int)
    assert uncompacted_pickle_bytes > 5 * transfer_buffer.nbytes
    assert broadcast_pickle_bytes < int(transfer_buffer.nbytes * 1.25)
    assert broadcast_pickle_bytes < uncompacted_pickle_bytes // 4

    assert len(returned_messages) == 1
    sent_message = returned_messages[0]
    assert sent_message is not original_message
    assert sent_message.request_id == "req-1"
    assert sent_message.type == "new_request"
    assert sent_message.generation == 3

    sent_payload = sent_message.data
    assert isinstance(sent_payload, StagePayload)
    assert sent_payload is not original_payload
    assert sent_payload.request_id == "req-1"
    assert sent_payload.request is original_payload.request

    # Original cached message and payload keep their original views unmutated.
    assert original_message.data is original_payload
    assert original_payload.data["image_embeds"] is views[0]
    assert views[0].untyped_storage().nbytes() == transfer_buffer.nbytes

    follower_messages = captured["unpickled"]
    assert isinstance(follower_messages, list)
    assert len(follower_messages) == 1
    follower_payload = follower_messages[0].data
    assert isinstance(follower_payload, StagePayload)

    for payload in (sent_payload, follower_payload):
        payload_tensors = [
            payload.data["image_embeds"],
            payload.data["deepstack_embeds"][0],
            payload.data["deepstack_embeds"][1],
            payload.data["deepstack_embeds"][2],
            payload.data["image_grid_thw"],
            payload.data["token_counts"][0],
        ]
        for actual, expected in zip(payload_tensors, views, strict=True):
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            assert actual.device == torch.device("cpu")
            assert actual.untyped_storage().nbytes() == actual.nbytes
            assert torch.equal(actual, expected)


def test_tp_entry_rank_preserves_shared_tensor_identity_across_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer_buffer, views = make_image_request_views()
    shared_embed = views[0]
    shared_grid = views[4]
    original_payload = StagePayload(
        request_id="req-shared",
        request=OmniRequest(inputs="shared"),
        data={
            "primary": shared_embed,
            "nested": [shared_embed, shared_grid],
            "pair": (shared_embed, shared_grid),
        },
    )
    original_message = IncomingMessage(
        request_id="req-shared",
        type="new_request",
        data=original_payload,
    )

    scheduler = RecvSchedulerStub(tp_size=2, is_entry_rank=True, rank=0)
    captured: dict[str, object] = {}

    def fake_broadcast(
        data: list[IncomingMessage],
        rank: int,
        dist_group: object,
        src: int = 0,
    ) -> list[IncomingMessage]:
        assert rank == 0
        assert src == 0
        assert dist_group is scheduler.tp_cpu_group
        serialized = pickle.dumps(data)
        captured["pickle_bytes"] = len(serialized)
        captured["unpickled"] = pickle.loads(serialized)
        return data

    monkeypatch.setattr(omni_scheduler, "broadcast_pyobj", fake_broadcast)
    scheduler.inbox.put(original_message)

    returned_messages = scheduler.recv_scheduler_messages()
    sent_data = returned_messages[0].data.data
    follower_data = captured["unpickled"][0].data.data

    for data in (sent_data, follower_data):
        assert data["primary"] is data["nested"][0]
        assert data["primary"] is data["pair"][0]
        assert data["nested"][1] is data["pair"][1]
        assert torch.equal(data["primary"], shared_embed)
        assert torch.equal(data["nested"][1], shared_grid)
        assert data["primary"].untyped_storage().nbytes() == shared_embed.nbytes
        assert data["nested"][1].untyped_storage().nbytes() == shared_grid.nbytes

    expected_data_bytes = shared_embed.nbytes + shared_grid.nbytes
    assert captured["pickle_bytes"] < expected_data_bytes + 8192
    assert captured["pickle_bytes"] < transfer_buffer.nbytes
    assert original_payload.data["primary"] is shared_embed


def test_tp1_keeps_relay_views_without_copying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer_buffer, views = make_image_request_views()
    original_payload = StagePayload(
        request_id="req-tp1",
        request=OmniRequest(inputs="tp1"),
        data={"image_embeds": views[0], "grid": views[4]},
    )
    original_message = IncomingMessage(
        request_id="req-tp1",
        type="new_request",
        data=original_payload,
    )

    def fail_broadcast(*args: object, **kwargs: object) -> list[IncomingMessage]:
        raise AssertionError(
            f"TP=1 should not call broadcast_pyobj: args={args}, kwargs={kwargs}"
        )

    monkeypatch.setattr(omni_scheduler, "broadcast_pyobj", fail_broadcast)

    scheduler = RecvSchedulerStub(tp_size=1, is_entry_rank=True, rank=0)
    scheduler.inbox.put(original_message)

    returned_messages = scheduler.recv_scheduler_messages()

    assert returned_messages == [original_message]
    assert returned_messages[0] is original_message
    assert returned_messages[0].data is original_payload
    assert returned_messages[0].data.data["image_embeds"] is views[0]
    assert views[0].untyped_storage().nbytes() == transfer_buffer.nbytes


def test_tp_follower_does_not_drain_or_compact_local_inbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, views = make_image_request_views()
    stale_local_message = IncomingMessage(
        request_id="req-local",
        type="new_request",
        data=StagePayload(
            request_id="req-local",
            request=OmniRequest(inputs="unused"),
            data={"image_embeds": views[0]},
        ),
    )
    received_from_rank0 = [IncomingMessage(request_id="req-from-0", type="abort")]
    captured: dict[str, object] = {}

    def fake_broadcast(
        data: list[IncomingMessage],
        rank: int,
        dist_group: object,
        src: int = 0,
    ) -> list[IncomingMessage]:
        captured["data"] = data
        captured["rank"] = rank
        captured["src"] = src
        captured["dist_group"] = dist_group
        return received_from_rank0

    monkeypatch.setattr(omni_scheduler, "broadcast_pyobj", fake_broadcast)

    scheduler = RecvSchedulerStub(tp_size=2, is_entry_rank=False, rank=1)
    scheduler.inbox.put(stale_local_message)

    returned_messages = scheduler.recv_scheduler_messages()

    assert captured["data"] == []
    assert captured["rank"] == 1
    assert captured["src"] == 0
    assert captured["dist_group"] is scheduler.tp_cpu_group
    assert returned_messages is received_from_rank0
    assert scheduler.inbox.get_nowait() is stale_local_message


def test_non_request_and_compact_or_non_strided_messages_stay_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, views = make_image_request_views()
    abort_message = IncomingMessage(request_id="req-abort", type="abort")
    stream_message = IncomingMessage(
        request_id="req-stream",
        type="stream_chunk",
        data=views[0],
    )
    text_only_message = IncomingMessage(
        request_id="req-text",
        type="new_request",
        data=StagePayload(
            request_id="req-text",
            request=OmniRequest(inputs="hello"),
            data={"prompt": "hello"},
        ),
    )
    compact_tensor = torch.arange(16, dtype=torch.int64)
    expanded_tensor = torch.ones(1, dtype=torch.int64).expand(1024)
    sparse_tensor = torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [1, 0]]),
        torch.tensor([1.0, 2.0]),
        (2, 2),
    )
    already_compact_message = IncomingMessage(
        request_id="req-compact",
        type="new_request",
        data=StagePayload(
            request_id="req-compact",
            request=OmniRequest(inputs="compact"),
            data={
                "compact": compact_tensor,
                "expanded": expanded_tensor,
                "sparse": sparse_tensor,
            },
        ),
    )

    scheduler = RecvSchedulerStub(tp_size=2, is_entry_rank=True, rank=0)
    sent_batches: list[list[IncomingMessage]] = []

    def fake_broadcast(
        data: list[IncomingMessage],
        rank: int,
        dist_group: object,
        src: int = 0,
    ) -> list[IncomingMessage]:
        assert rank == 0
        assert src == 0
        assert dist_group is scheduler.tp_cpu_group
        sent_batches.append(data)
        return data

    monkeypatch.setattr(omni_scheduler, "broadcast_pyobj", fake_broadcast)

    expected_messages = [
        abort_message,
        stream_message,
        text_only_message,
        already_compact_message,
    ]
    for message in expected_messages:
        scheduler.inbox.put(message)

    returned_messages = scheduler.recv_scheduler_messages()

    assert len(sent_batches) == 1
    assert len(returned_messages) == len(expected_messages)
    for actual, expected in zip(returned_messages, expected_messages, strict=True):
        assert actual is expected
    assert already_compact_message.data.data["compact"] is compact_tensor
    assert already_compact_message.data.data["expanded"] is expanded_tensor
    assert already_compact_message.data.data["sparse"] is sparse_tensor


def test_compaction_under_inference_mode_handles_mixed_views_and_compact_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer_buffer = torch.arange(1 << 14, dtype=torch.float32).view(torch.uint8)
    transposed_view = (
        transfer_buffer[: 8 * 16 * 4].view(torch.float32).reshape(8, 16).t()
    )
    empty_view = transfer_buffer[0:0].view(torch.float32).reshape(0, 16)
    compact_tensor = torch.arange(8, dtype=torch.int64)
    expanded_tensor = torch.ones(1, dtype=torch.int64).expand(1024)
    original_payload = StagePayload(
        request_id="req-views",
        request=OmniRequest(inputs="views"),
        data={
            "transposed": transposed_view,
            "empty": empty_view,
            "compact": compact_tensor,
            "expanded": expanded_tensor,
        },
    )
    original_message = IncomingMessage(
        request_id="req-views",
        type="new_request",
        data=original_payload,
    )

    scheduler = RecvSchedulerStub(tp_size=2, is_entry_rank=True, rank=0)
    unpickled_batches: list[list[IncomingMessage]] = []

    def fake_broadcast(
        data: list[IncomingMessage],
        rank: int,
        dist_group: object,
        src: int = 0,
    ) -> list[IncomingMessage]:
        assert rank == 0
        assert src == 0
        assert dist_group is scheduler.tp_cpu_group
        unpickled_batches.append(pickle.loads(pickle.dumps(data)))
        return data

    monkeypatch.setattr(omni_scheduler, "broadcast_pyobj", fake_broadcast)
    scheduler.inbox.put(original_message)

    with torch.inference_mode():
        returned_messages = scheduler.recv_scheduler_messages()

    sent_data = returned_messages[0].data.data
    follower_data = unpickled_batches[0][0].data.data

    assert sent_data["transposed"] is not transposed_view
    assert sent_data["empty"] is not empty_view
    assert sent_data["compact"] is compact_tensor
    assert sent_data["expanded"] is expanded_tensor
    assert not sent_data["transposed"].is_inference()
    assert not sent_data["empty"].is_inference()
    assert original_payload.data["transposed"] is transposed_view

    for data in (sent_data, follower_data):
        assert torch.equal(data["transposed"], transposed_view)
        assert data["transposed"].stride() == transposed_view.stride()
        assert data["transposed"].untyped_storage().nbytes() == transposed_view.nbytes
        assert data["empty"].shape == (0, 16)
        assert data["empty"].dtype == torch.float32
        assert data["empty"].untyped_storage().nbytes() == 0
        assert torch.equal(data["compact"], compact_tensor)
        assert torch.equal(data["expanded"], expanded_tensor)
