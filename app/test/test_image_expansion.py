from __future__ import annotations

import base64
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.nodes.agent import _expand_latest_images

PNG = b"\x89PNG\r\x1a\n\x00\x00\x00\x0dIHDRfake"


@pytest.fixture
def uploads_dir(tmp_path: Path) -> Path:
    (tmp_path / "e32da334000000000000000000000001.png").write_bytes(PNG)
    return tmp_path


async def test_state_messages_keep_their_markers_and_only_the_llm_copy_is_multimodal(
    uploads_dir: Path,
) -> None:
    marker = "\n[图片: e32da334000000000000000000000001]"
    system = SystemMessage(content="system")
    human = HumanMessage(content="帮我看看这个图片" + marker, id="m1")
    messages = [system, human]

    llm_messages = await _expand_latest_images(messages, uploads_dir)

    # The model call sees the image inline.
    expanded = llm_messages[1]
    assert expanded is not human
    blocks = expanded.content
    assert blocks[0] == {"type": "text", "text": "帮我看看这个图片"}
    assert blocks[1]["type"] == "image"
    assert base64.b64decode(blocks[1]["base64"]) == PNG
    assert expanded.id == "m1"

    # The caller's list still carries the marker text — this is what reaches
    # the checkpoint and, through it, the history API.
    assert human.content == "帮我看看这个图片" + marker
    assert messages[0] is system


async def test_older_turns_keep_their_markers(uploads_dir: Path) -> None:
    marker = "\n[图片: e32da334000000000000000000000001]"
    old = HumanMessage(content="第一次提问" + marker, id="m0")
    new = HumanMessage(content="这次没有图", id="m1")
    messages = [old, new]

    llm_messages = await _expand_latest_images(messages, uploads_dir)

    assert llm_messages[0] is old  # untouched: read_image fetches it on demand
    assert llm_messages[1] is new


async def test_messages_without_images_are_returned_unchanged(uploads_dir: Path) -> None:
    messages = [SystemMessage(content="s"), HumanMessage(content="没有图片", id="m1")]
    llm_messages = await _expand_latest_images(messages, uploads_dir)
    assert llm_messages is messages


async def test_an_unreadable_image_degrades_to_a_note(uploads_dir: Path) -> None:
    marker = "\n[图片: ffffffffffffffffffffffffffffffff]"
    human = HumanMessage(content="看看" + marker, id="m1")
    messages = [human]

    llm_messages = await _expand_latest_images(messages, uploads_dir)

    expanded = llm_messages[0]
    assert expanded is not human
    # The note replaces the image; the state message keeps its marker.
    assert expanded.content == [
        {"type": "text", "text": "看看"},
        {"type": "text", "text": "[图片 ffffffffffffffffffffffffffffffff 无法读取]"},
    ]
    assert human.content == "看看" + marker


async def test_an_already_multimodal_message_is_left_alone(uploads_dir: Path) -> None:
    human = HumanMessage(
        content=[{"type": "text", "text": "inline"}],
        id="m1",
    )
    messages = [human]
    llm_messages = await _expand_latest_images(messages, uploads_dir)
    assert llm_messages is messages
    assert llm_messages[0] is human
