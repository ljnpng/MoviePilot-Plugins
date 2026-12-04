"""使用容器内匹配的 V2 宿主，隔离配置后加载 fork 的插件。"""

import os
import socket
import tempfile
from pathlib import Path

import pytest


_test_configuration = tempfile.TemporaryDirectory(prefix="autosub-test-config-")
os.environ["CONFIG_DIR"] = _test_configuration.name

from app.testing.bootstrap import prepare_backend

prepare_backend()

import app.plugins

app.plugins.__path__.insert(0, str(Path(__file__).resolve().parents[3] / "plugins.v2"))


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("字幕测试禁止访问网络")

    monkeypatch.setattr(socket.socket, "connect", denied)
