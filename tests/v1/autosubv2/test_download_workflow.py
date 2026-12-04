import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.plugins.autosubv2 import AutoSubv2, TaskStatus
from app.plugins.autosubv2.download_workflow import DownloadWorkflow


@pytest.fixture
def scenario(tmp_path):
    downloads = tmp_path / "downloads"
    media = tmp_path / "media"
    downloads.mkdir()
    media.mkdir()
    source = downloads / "Original.S01E01.mkv"
    source.write_bytes(b"download video")
    target = media / "Renamed.S01E01.mkv"
    history = {}
    saved = []
    queue = []
    files = [{"name": source.name, "priority": 1, "progress": 1}]
    workflow = DownloadWorkflow(
        state=None, save=lambda state: saved.append(copy.deepcopy(state)), enqueue=lambda source, manual: queue.append(source),
        history_lookup=history.get, download_roots=[downloads], media_roots=[media],
        extensions=[".mkv"], file_lookup=lambda *args: files,
    )
    torrent = SimpleNamespace(downloader="qb", hash="abc", progress=20,
                              content_path=str(source), path=source, save_path=str(downloads))
    return SimpleNamespace(workflow=workflow, source=source, target=target, history=history,
                           queue=queue, saved=saved, torrent=torrent, files=files,
                           downloads=downloads, media=media)


def complete_download(scenario):
    scenario.workflow.poll([scenario.torrent])
    scenario.torrent.progress = 100
    scenario.workflow.poll([scenario.torrent])


def complete_copy(scenario, **changes):
    scenario.target.write_bytes(scenario.source.read_bytes())
    values = dict(status=True, src_storage="local", dest_storage="local", mode="copy",
                  dest=str(scenario.target), download_hash="abc", downloader="qb")
    values.update(changes)
    scenario.history[str(scenario.source)] = SimpleNamespace(**values)


def generate_subtitle(scenario):
    output = scenario.source.with_suffix(".zh.机翻.srt")
    output.write_text("1\n00:00:01,000 --> 00:00:02,000\n你好\nHello\n", encoding="utf8")
    scenario.workflow.generated(str(scenario.source), [output])
    return output


def test_download_completion_uses_source_once_even_after_already_transferred(scenario):
    complete_download(scenario)
    scenario.workflow.poll([scenario.torrent])
    assert scenario.queue == [str(scenario.source)]
    assert scenario.workflow.state["jobs"][str(scenario.source)]["download_hash"] == "abc"


def test_first_enable_skips_existing_seeds_but_manual_can_process_them(scenario):
    scenario.torrent.progress = 100
    scenario.workflow.poll([scenario.torrent])
    assert scenario.queue == []
    scenario.workflow.register_manual(scenario.source)
    assert scenario.queue == [str(scenario.source)]


def test_failed_query_does_not_initialize_baseline(scenario):
    scenario.workflow.poll(None)
    assert not scenario.workflow.state["initialized"]


def test_unselected_or_incomplete_video_is_not_processed(scenario):
    scenario.files[0]["priority"] = 0
    complete_download(scenario)
    assert scenario.queue == []
    scenario.files[0].update(priority=1, progress=0.5)
    scenario.workflow.poll([scenario.torrent])
    assert scenario.queue == []
    scenario.files[0]["progress"] = 1
    scenario.workflow.poll([scenario.torrent])
    assert scenario.queue == [str(scenario.source)]


@pytest.mark.parametrize("translation_first", [True, False])
def test_copy_and_translation_can_finish_in_either_order(scenario, translation_first):
    complete_download(scenario)
    if translation_first:
        output = generate_subtitle(scenario)
        assert scenario.workflow.state["jobs"][str(scenario.source)]["status"] == "generated"
        complete_copy(scenario)
    else:
        complete_copy(scenario)
        output = generate_subtitle(scenario)
    scenario.workflow.reconcile()
    destination = scenario.target.with_suffix(".zh.机翻.srt")
    assert destination.read_bytes() == output.read_bytes()
    assert scenario.source.read_bytes() == b"download video"
    assert scenario.target.read_bytes() == b"download video"
    assert sorted(path.name for path in scenario.media.iterdir()) == sorted([destination.name, scenario.target.name])
    assert scenario.workflow.state["jobs"][str(scenario.source)]["status"] == "delivered"


def test_pending_delivery_recovers_after_restart_without_retranslating(scenario):
    complete_download(scenario)
    generate_subtitle(scenario)
    state = scenario.saved[-1]
    queue = []
    restored = DownloadWorkflow(
        state=state, save=lambda state: None, enqueue=lambda source, manual: queue.append(source), history_lookup=scenario.history.get,
        download_roots=[scenario.downloads], media_roots=[scenario.media], extensions=[".mkv"],
        file_lookup=lambda *args: scenario.files,
    )
    complete_copy(scenario)
    restored.resume()
    assert queue == []
    assert scenario.target.with_suffix(".zh.机翻.srt").exists()


def test_interrupted_generation_is_requeued_after_restart(scenario):
    complete_download(scenario)
    queue = []
    restored = DownloadWorkflow(
        state=scenario.saved[-1], save=lambda state: None, enqueue=lambda source, manual: queue.append(source),
        history_lookup=scenario.history.get, download_roots=[scenario.downloads],
        media_roots=[scenario.media], extensions=[".mkv"], file_lookup=lambda *args: scenario.files,
    )
    restored.resume()
    assert queue == [str(scenario.source)]


def test_existing_different_subtitle_is_preserved_and_delivery_can_retry(scenario):
    complete_download(scenario)
    complete_copy(scenario)
    destination = scenario.target.with_suffix(".zh.机翻.srt")
    destination.write_text("existing subtitle")
    output = generate_subtitle(scenario)
    job = scenario.workflow.state["jobs"][str(scenario.source)]
    assert job["status"] == "generated"
    assert "内容不同" in job["error"]
    assert destination.read_text() == "existing subtitle"
    destination.write_bytes(output.read_bytes())
    scenario.workflow.reconcile()
    assert job["status"] == "delivered"
    assert not list(scenario.media.glob(".autosub-*"))


@pytest.mark.parametrize("changes", [
    {"status": False}, {"mode": "move"}, {"download_hash": "other"},
    {"downloader": "other"}, {"dest_storage": "remote"},
])
def test_unrelated_or_unsupported_transfer_does_not_receive_subtitle(scenario, changes):
    complete_download(scenario)
    complete_copy(scenario, **changes)
    generate_subtitle(scenario)
    assert not scenario.target.with_suffix(".zh.机翻.srt").exists()
    assert scenario.workflow.state["jobs"][str(scenario.source)]["status"] == "generated"


def test_manual_path_must_be_in_download_directory(scenario):
    scenario.target.write_bytes(b"library video")
    with pytest.raises(ValueError, match="下载目录"):
        scenario.workflow.register_manual(scenario.target)


def test_deleted_source_reports_failed_generation(scenario):
    complete_download(scenario)
    scenario.source.unlink()
    plugin = object.__new__(AutoSubv2)
    plugin._file_size = 0
    plugin._send_notify = False
    assert plugin._AutoSubv2__process_autosub(str(scenario.source)) == TaskStatus.FAILED


def test_generation_reads_source_and_publishes_only_translated_subtitle(scenario):
    complete_download(scenario)
    complete_copy(scenario)
    external = scenario.source.with_suffix(".en.srt")
    external.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n")
    plugin = object.__new__(AutoSubv2)
    plugin._file_size = 0
    plugin._send_notify = False
    plugin._translate_zh = True
    plugin._enable_asr = False
    plugin._workflow = scenario.workflow
    plugin._AutoSubv2__target_subtitle_exists = Mock(return_value=False)
    plugin._AutoSubv2__generate_subtitle = Mock(return_value=(True, "en", external))
    plugin._AutoSubv2__translate_zh_subtitle = lambda lang, source, target: Path(target).write_text("你好\nHello")
    assert plugin._AutoSubv2__process_autosub(str(scenario.source)) == TaskStatus.COMPLETED
    plugin._AutoSubv2__generate_subtitle.assert_called_once_with(str(scenario.source), str(scenario.source.with_suffix("")), False)
    assert scenario.target.with_suffix(".zh.机翻.srt").read_text() == "你好\nHello"
    assert not scenario.target.with_suffix(".en.srt").exists()


def test_transfer_event_only_retries_delivery():
    plugin = object.__new__(AutoSubv2)
    plugin._running = True
    plugin._workflow = Mock()
    plugin.add_task = Mock()
    plugin.on_transfer_complete(SimpleNamespace(event_data={}))
    plugin._workflow.reconcile.assert_called_once_with()
    plugin.add_task.assert_not_called()


def test_plugin_lifecycle_can_run_in_manual_only_mode():
    plugin = object.__new__(AutoSubv2)
    plugin.get_data = Mock(return_value=None)
    plugin.save_data = Mock()
    plugin.chain = Mock()
    try:
        plugin.init_plugin({"enabled": True, "enable_asr": False, "translate_zh": False,
                            "listen_download_complete": False})
        assert plugin.get_state()
        assert plugin.get_service()[0]["kwargs"] == {"seconds": 30}
        plugin.chain.list_torrents.assert_not_called()
        plugin.init_plugin({"enabled": False, "enable_asr": False})
        assert not plugin.get_state()
    finally:
        plugin.stop_service()


def test_stopping_active_generation_keeps_it_resumable(scenario):
    from threading import Event

    started = Event()
    persisted = {}
    plugin = object.__new__(AutoSubv2)
    plugin.get_data = lambda key: copy.deepcopy(persisted.get(key))
    plugin.save_data = lambda key, value: persisted.update({key: copy.deepcopy(value)})
    plugin.chain = Mock()

    def processing(source):
        started.set()
        plugin._event.wait(timeout=3)
        return TaskStatus.FAILED

    plugin._AutoSubv2__process_autosub = processing
    try:
        plugin.init_plugin({"enabled": True, "enable_asr": False, "translate_zh": False,
                            "download_roots": str(scenario.downloads), "media_roots": str(scenario.media)})
        plugin._workflow.register_manual(scenario.source)
        assert started.wait(timeout=3)
        plugin.stop_service()
        assert persisted["download_workflow"]["jobs"][str(scenario.source)]["status"] == "queued"
    finally:
        plugin.stop_service()
