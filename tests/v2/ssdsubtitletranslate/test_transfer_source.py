import copy
import queue
from datetime import datetime
from pathlib import Path
from threading import Event, RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.plugins.ssdsubtitletranslate import SsdSubtitleTranslate, TaskItem, TaskSource, TaskStatus
from app.plugins.ssdsubtitletranslate.ffmpeg import Ffmpeg
from app.plugins.ssdsubtitletranslate.subtitle_output import publish_subtitle


@pytest.fixture
def scenario(tmp_path):
    downloads = tmp_path / "ssd"
    media = tmp_path / "hdd"
    downloads.mkdir()
    media.mkdir()
    source = downloads / "Original.S01E01.mkv"
    target = media / "Renamed.S01E01.mkv"
    source.write_bytes(b"source video")
    target.write_bytes(b"library video")
    saved = {}
    plugin = object.__new__(SsdSubtitleTranslate)
    plugin._tasks = {}
    plugin._tasks_lock = RLock()
    plugin._pending_tasks = {}
    plugin._task_queue = queue.Queue()
    plugin._current_processing_task = None
    plugin._consumer_thread = None
    plugin._running = True
    plugin._listen_transfer_event = True
    plugin._source_directory = downloads
    plugin._file_size = 0
    plugin._translate_zh = True
    plugin._translate_preference = "english_first"
    plugin._send_notify = False
    plugin._enable_merge = False
    plugin._enable_batch = False
    plugin._batch_size = 10
    plugin._context_window = 0
    plugin._max_retries = 3
    plugin._event = Event()
    plugin._openai = Mock()
    plugin._openai.translate_to_zh.return_value = (True, "你好")
    plugin.save_data = lambda key, value: saved.update({key: copy.deepcopy(value)})
    plugin.get_data = lambda key: copy.deepcopy(saved.get(key))
    source_item = SimpleNamespace(path=str(source), storage="local")
    target_item = SimpleNamespace(path=str(target), storage="local")
    transfer = SimpleNamespace(
        success=True,
        transfer_type="copy",
        target_item=target_item,
        file_list_new=[str(target)],
    )
    event = SimpleNamespace(
        event_data={
            "fileitem": source_item,
            "transferinfo": transfer,
            "mediainfo": SimpleNamespace(original_language="en"),
        }
    )
    return SimpleNamespace(
        plugin=plugin,
        source=source,
        target=target,
        downloads=downloads,
        media=media,
        event=event,
        transfer=transfer,
        saved=saved,
    )


def english_subtitle(scenario, content="1\n00:00:01,000 --> 00:00:02,000\nHello\n"):
    subtitle = scenario.source.with_suffix(".en.srt")
    subtitle.write_text(content, encoding="utf8")
    return subtitle


def mock_metadata(monkeypatch, streams=None):
    payload = {"streams": streams if streams is not None else [{"codec_type": "audio", "tags": {"language": "eng"}}]}
    metadata = Mock(return_value=payload)
    monkeypatch.setattr(Ffmpeg, "get_video_metadata", metadata)
    return metadata


def test_transfer_event_queues_ssd_source_and_actual_hdd_destination(scenario):
    scenario.plugin.on_transfer_complete(scenario.event)
    scenario.plugin.on_transfer_complete(scenario.event)
    assert scenario.plugin._task_queue.qsize() == 1
    task = scenario.plugin._task_queue.get_nowait()
    assert task.video_file == str(scenario.source)
    assert task.target_video == str(scenario.target)
    assert task.source == TaskSource.EVENT
    restored = scenario.plugin.load_tasks()[task.task_id]
    assert restored.target_video == str(scenario.target)


@pytest.mark.parametrize(
    "reason",
    [
        "disabled",
        "automatic_off",
        "move",
        "failed",
        "remote_source",
        "remote_target",
        "missing_source",
        "missing_target",
        "missing_source_item",
    ],
)
def test_unsupported_transfer_is_not_queued(scenario, reason):
    if reason == "disabled":
        scenario.plugin._running = False
    elif reason == "automatic_off":
        scenario.plugin._listen_transfer_event = False
    elif reason == "move":
        scenario.transfer.transfer_type = "move"
    elif reason == "failed":
        scenario.transfer.success = False
    elif reason == "remote_source":
        scenario.event.event_data["fileitem"].storage = "remote"
    elif reason == "remote_target":
        scenario.transfer.target_item.storage = "remote"
    elif reason == "missing_source":
        scenario.source.unlink()
    elif reason == "missing_target":
        scenario.target.unlink()
    else:
        scenario.event.event_data.pop("fileitem")
    scenario.plugin.on_transfer_complete(scenario.event)
    assert scenario.plugin._task_queue.empty()


def test_chinese_original_language_still_skips_automatic_processing(scenario):
    scenario.event.event_data["mediainfo"].original_language = "zh"
    scenario.plugin.on_transfer_complete(scenario.event)
    assert scenario.plugin._task_queue.empty()


def test_source_outside_ssd_directory_is_rejected(scenario):
    outside = scenario.media / "Other.mkv"
    outside.write_bytes(b"hdd source")
    scenario.event.event_data["fileitem"].path = str(outside)
    scenario.plugin.on_transfer_complete(scenario.event)
    assert scenario.plugin._task_queue.empty()


def test_existing_external_subtitle_is_read_before_its_library_copy(scenario, monkeypatch):
    external = english_subtitle(scenario)
    metadata = mock_metadata(monkeypatch)
    original_open = Path.open

    def guard_video_read(path, mode="r", *args, **kwargs):
        if path == scenario.target and "r" in mode:
            raise AssertionError("HDD video content must never be read")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard_video_read)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.COMPLETED
    assert metadata.call_count == 1
    assert metadata.call_args.args == (str(scenario.source),)
    translated = scenario.target.with_suffix(".zh.机翻.srt").read_text()
    assert "你好\nHello" in translated
    assert scenario.target.with_suffix(".zh.机翻.srt").stat().st_mode & 0o777 == 0o644
    assert scenario.source.with_suffix(".zh.机翻.srt").stat().st_mode & 0o777 == 0o644
    assert external.read_text().endswith("Hello\n")
    assert not scenario.target.with_suffix(".en.srt").exists()
    assert not list(scenario.media.glob(".autosub-*"))


def test_embedded_subtitle_extraction_reads_only_ssd_video(scenario, monkeypatch):
    metadata = mock_metadata(
        monkeypatch,
        streams=[
            {"codec_type": "audio", "tags": {"language": "eng"}},
            {"codec_type": "subtitle", "codec_name": "subrip", "tags": {"language": "eng"}},
        ],
    )

    def fake_extract(video_path, subtitle_path, subtitle_index=None):
        assert video_path == str(scenario.source)
        assert subtitle_index == 0
        Path(subtitle_path).write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n", encoding="utf8")
        return True

    extract = Mock(side_effect=fake_extract)
    monkeypatch.setattr(Ffmpeg, "extract_subtitle_from_video", extract)

    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.COMPLETED
    assert metadata.call_count == 1
    extract.assert_called_once()
    assert scenario.target.with_suffix(".zh.机翻.srt").exists()


def test_no_available_subtitle_fails_cleanly(scenario, monkeypatch):
    mock_metadata(monkeypatch)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    scenario.plugin._openai.translate_to_zh.assert_not_called()


def test_missing_ssd_file_never_falls_back_to_hdd(scenario, monkeypatch):
    scenario.source.unlink()
    metadata = mock_metadata(monkeypatch)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    metadata.assert_not_called()
    scenario.plugin._openai.translate_to_zh.assert_not_called()


@pytest.mark.parametrize("suffix", [".zh.srt", ".chs.srt", ".zh-CN.srt", ".zh-Hans.srt"])
def test_existing_chinese_subtitle_skips_translation(scenario, monkeypatch, suffix):
    scenario.source.with_suffix(suffix).write_text("已有中文字幕", encoding="utf8")
    metadata = mock_metadata(monkeypatch)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.IGNORED
    metadata.assert_not_called()
    scenario.plugin._openai.translate_to_zh.assert_not_called()


def test_batch_translation_handles_multiline_cues(scenario, monkeypatch):
    english_subtitle(
        scenario,
        content=(
            "1\n00:00:01,000 --> 00:00:02,000\nLine one\nLine two\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nSecond cue\n"
        ),
    )
    mock_metadata(monkeypatch)
    scenario.plugin._enable_batch = True
    scenario.plugin._batch_size = 10
    scenario.plugin._openai.translate_to_zh.return_value = (True, "第一句\n第二句")

    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.COMPLETED
    scenario.plugin._openai.translate_to_zh.assert_called_once()
    sent_text = scenario.plugin._openai.translate_to_zh.call_args.args[0]
    assert sent_text == "Line one Line two\nSecond cue"
    translated = scenario.target.with_suffix(".zh.机翻.srt").read_text(encoding="utf8")
    assert "第一句\nLine one\nLine two" in translated
    assert "第二句\nSecond cue" in translated


def test_gb18030_even_length_srt_is_decoded_without_utf16_mojibake(scenario, monkeypatch):
    # 构造无 BOM 且总字节数为偶数的 GB18030 SRT，验证不会被 utf-16 误解为乱码。
    content = "1\n00:00:01,000 --> 00:00:02,000\n测试字幕!\n"
    raw = content.encode("gb18030")
    if len(raw) % 2 != 0:
        content = "1\n00:00:01,000 --> 00:00:02,000\n测试字幕!!\n"
        raw = content.encode("gb18030")
    assert len(raw) % 2 == 0

    subtitle = scenario.source.with_suffix(".en.srt")
    subtitle.write_bytes(raw)
    mock_metadata(monkeypatch)
    scenario.plugin._openai.translate_to_zh.return_value = (True, "译文")

    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.COMPLETED
    sent_text = scenario.plugin._openai.translate_to_zh.call_args.args[0]
    assert sent_text.startswith("测试字幕!")
    translated = scenario.target.with_suffix(".zh.机翻.srt").read_text(encoding="utf8")
    assert "译文\n测试字幕!" in translated


@pytest.mark.parametrize("process_directory", [False, True])
def test_manual_processing_uses_successful_copy_history(scenario, monkeypatch, process_directory):
    history = SimpleNamespace(
        status=True,
        mode="copy",
        src_storage="local",
        dest_storage="local",
        dest=str(scenario.target),
    )
    lookup = Mock(return_value=history)
    monkeypatch.setattr(
        "app.plugins.ssdsubtitletranslate.TransferHistoryOper",
        lambda: SimpleNamespace(get_by_src=lookup),
    )
    scenario.plugin._listen_transfer_event = False
    scenario.plugin._run_at_once([str(scenario.downloads if process_directory else scenario.source)])
    task = scenario.plugin._task_queue.get_nowait()
    assert task.source == TaskSource.MANUAL
    assert task.target_video == str(scenario.target)
    lookup.assert_called_once_with(str(scenario.source), storage="local")


def test_manual_processing_without_copy_history_is_skipped(scenario, monkeypatch):
    monkeypatch.setattr(
        "app.plugins.ssdsubtitletranslate.TransferHistoryOper",
        lambda: SimpleNamespace(get_by_src=lambda *args, **kwargs: None),
    )
    scenario.plugin._run_at_once([str(scenario.source)])
    assert scenario.plugin._task_queue.empty()


def test_conflicting_subtitle_is_preserved_and_manual_retry_reuses_translation(scenario):
    output = scenario.source.with_suffix(".zh.机翻.srt")
    output.write_text("1\n00:00:01,000 --> 00:00:02,000\n你好\nHello\n", encoding="utf8")
    destination = scenario.target.with_suffix(".zh.机翻.srt")
    destination.write_text("existing subtitle", encoding="utf8")
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    assert destination.read_text(encoding="utf8") == "existing subtitle"
    destination.unlink()
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.COMPLETED
    assert destination.read_text(encoding="utf8") == output.read_text(encoding="utf8")
    scenario.plugin._openai.translate_to_zh.assert_not_called()


def test_raw_generation_publishes_original_language_subtitle(scenario, monkeypatch):
    scenario.plugin._translate_zh = False
    generated = english_subtitle(scenario)
    mock_metadata(monkeypatch)
    assert scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target)) == TaskStatus.COMPLETED
    assert scenario.target.with_suffix(".en.srt").read_bytes() == generated.read_bytes()


def test_subtitle_publication_rejects_unrelated_file(scenario):
    unrelated = scenario.downloads / "Other.zh.srt"
    unrelated.write_text("wrong video", encoding="utf8")
    with pytest.raises(ValueError, match="不属于"):
        publish_subtitle(unrelated, scenario.source, scenario.target)


def test_historical_tasks_without_destination_can_still_be_displayed(scenario):
    task = TaskItem(task_id="old", video_file=str(scenario.source), source=TaskSource.MANUAL, add_time=datetime.now())
    payload = scenario.plugin._serialize_task(task)
    payload.pop("target_video")
    scenario.saved["tasks"] = {"old": payload}
    assert scenario.plugin.load_tasks()["old"].target_video is None
    assert scenario.plugin.get_page()


def test_reload_while_translation_in_flight_isolates_old_worker_from_new_queue(scenario, monkeypatch):
    mock_metadata(monkeypatch)
    plugin = scenario.plugin
    plugin._running = False
    plugin._stop_timeout = 0.05
    plugin.update_config = lambda cfg: None

    source_a = scenario.source
    target_a = scenario.target
    english_subtitle(scenario, content="1\n00:00:01,000 --> 00:00:02,000\nHello A\n")

    source_b = scenario.downloads / "Original.S01E02.mkv"
    target_b = scenario.media / "Renamed.S01E02.mkv"
    source_b.write_bytes(b"source video b")
    target_b.write_bytes(b"library video b")
    source_b.with_suffix(".en.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHello B\n", encoding="utf8")

    old_request_started = Event()
    release_old_request = Event()
    new_request_done = Event()

    translator_v1 = Mock()

    def slow_translate(text, context=None, max_retries=3, stop_event=None):
        old_request_started.set()
        release_old_request.wait(timeout=5)
        return True, "旧译文"

    translator_v1.translate_to_zh.side_effect = slow_translate

    translator_v2 = Mock()

    def fast_translate(text, context=None, max_retries=3, stop_event=None):
        new_request_done.set()
        return True, "新译文"

    translator_v2.translate_to_zh.side_effect = fast_translate

    translators = iter([translator_v1, translator_v2])
    monkeypatch.setattr("app.plugins.ssdsubtitletranslate.OpenAi", lambda **kwargs: next(translators))

    config = {
        "enabled": True,
        "listen_transfer_event": True,
        "source_directory": str(scenario.downloads),
        "file_size": 0,
        "translate_zh": True,
        "use_chatgpt": False,
        "openai_key": "test-key",
        "openai_url": "https://example.invalid",
        "openai_model": "test-model",
        "enable_batch": False,
        "context_window": 0,
        "max_retries": 0,
    }

    try:
        plugin.init_plugin(config)
        old_thread = plugin._consumer_thread
        assert plugin.add_task(str(source_a), TaskSource.EVENT, str(target_a))
        assert old_request_started.wait(timeout=3)

        # 旧请求仍在阻塞时重载插件，stop_service 超时返回并启动新代际 worker。
        plugin.init_plugin(config)
        new_thread = plugin._consumer_thread
        assert new_thread is not old_thread
        assert old_thread.is_alive()
        translator_v1.close.assert_not_called()

        tasks_after_reload = plugin.load_tasks()
        task_a_id = next(iter(tasks_after_reload))
        assert tasks_after_reload[task_a_id].status == TaskStatus.FAILED

        # 新队列入队任务 B，同时放行阻塞中的旧请求，验证旧线程不会消费新队列或污染任务状态。
        assert plugin.add_task(str(source_b), TaskSource.EVENT, str(target_b))
        release_old_request.set()

        old_thread.join(timeout=3)
        assert not old_thread.is_alive()
        assert new_request_done.wait(timeout=3)
        plugin._task_queue.join()

        translator_v1.translate_to_zh.assert_called_once()
        translator_v1.close.assert_called_once()
        translator_v2.translate_to_zh.assert_called_once()
        translator_v2.close.assert_not_called()

        assert not target_a.with_suffix(".zh.机翻.srt").exists()
        assert "新译文\nHello B" in target_b.with_suffix(".zh.机翻.srt").read_text(encoding="utf8")

        final_tasks = plugin.load_tasks()
        assert final_tasks[task_a_id].status == TaskStatus.FAILED
        task_b = next(t for tid, t in final_tasks.items() if tid != task_a_id)
        assert task_b.status == TaskStatus.COMPLETED
    finally:
        release_old_request.set()
        plugin.stop_service()


def test_simultaneous_events_only_enqueue_one_task(scenario):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(8)

    def enqueue():
        barrier.wait(timeout=3)
        return scenario.plugin.add_task(str(scenario.source), TaskSource.EVENT, str(scenario.target))

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: enqueue(), range(8)))
    assert sum(results) == 1
    assert scenario.plugin._task_queue.qsize() == 1
    assert len(scenario.plugin.load_tasks()) == 1


def test_failed_translation_does_not_publish_or_cache_failure_marker(scenario, monkeypatch):
    original = english_subtitle(scenario)
    mock_metadata(monkeypatch)
    scenario.plugin._openai.translate_to_zh.return_value = (False, "upstream unavailable")
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    assert original.read_text().endswith("Hello\n")
    assert not scenario.source.with_suffix(".zh.机翻.srt").exists()
    assert not scenario.target.with_suffix(".zh.机翻.srt").exists()


def test_empty_subtitle_does_not_publish_or_cache_empty_translation(scenario, monkeypatch):
    english_subtitle(scenario, content="")
    mock_metadata(monkeypatch)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    scenario.plugin._openai.translate_to_zh.assert_not_called()
    assert not scenario.source.with_suffix(".zh.机翻.srt").exists()
    assert not scenario.target.with_suffix(".zh.机翻.srt").exists()


@pytest.mark.parametrize("suffix", [".en.srt", ".zh.机翻.srt"])
def test_sidecar_symlink_outside_source_directory_is_not_read(scenario, monkeypatch, suffix):
    outside = scenario.media / "outside.en.srt"
    outside.write_text("1\n00:00:01,000 --> 00:00:02,000\nOutside\n")
    scenario.source.with_suffix(suffix).symlink_to(outside)
    mock_metadata(monkeypatch)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    scenario.plugin._openai.translate_to_zh.assert_not_called()


def test_subtitle_directory_is_scanned_once(scenario, monkeypatch):
    import os

    english_subtitle(scenario)
    mock_metadata(monkeypatch)
    scan = Mock(wraps=os.scandir)
    monkeypatch.setattr("app.plugins.ssdsubtitletranslate.os.scandir", scan)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.COMPLETED
    scan.assert_called_once_with(scenario.downloads)


def test_initialization_preserves_existing_task_history(scenario):
    record = TaskItem(task_id="previous", video_file=str(scenario.source), source=TaskSource.EVENT,
                      add_time=datetime.now(), status=TaskStatus.COMPLETED, target_video=str(scenario.target))
    scenario.saved["tasks"] = {record.task_id: scenario.plugin._serialize_task(record)}
    scenario.plugin._tasks = None
    scenario.plugin.init_plugin({"enabled": False})
    assert scenario.plugin.load_tasks()["previous"].status == TaskStatus.COMPLETED


def test_failed_task_persistence_allows_retry_without_orphaned_queue_entry(scenario):
    save_data = scenario.plugin.save_data
    scenario.plugin.save_data = Mock(side_effect=RuntimeError("storage unavailable"))
    with pytest.raises(RuntimeError, match="storage unavailable"):
        scenario.plugin.add_task(str(scenario.source), TaskSource.EVENT, str(scenario.target))
    assert scenario.plugin._task_queue.empty()
    assert scenario.plugin._tasks == {}
    scenario.plugin.save_data = save_data
    assert scenario.plugin.add_task(str(scenario.source), TaskSource.EVENT, str(scenario.target))
    assert scenario.plugin._task_queue.qsize() == 1


def test_stopped_task_never_publishes_cached_subtitle(scenario):
    scenario.source.with_suffix(".zh.机翻.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\n你好\nHello\n")
    scenario.plugin._event.set()
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    assert not scenario.target.with_suffix(".zh.机翻.srt").exists()


def test_batch_api_failure_does_not_retry_every_cue(scenario, monkeypatch):
    english_subtitle(scenario, content="1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:03,000 --> 00:00:04,000\nWorld\n")
    mock_metadata(monkeypatch)
    scenario.plugin._enable_batch = True
    scenario.plugin._openai.translate_to_zh.return_value = (False, "HTTP 401")
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    scenario.plugin._openai.translate_to_zh.assert_called_once()
    assert not scenario.target.with_suffix(".zh.机翻.srt").exists()


def test_worker_persistence_error_records_failure_and_releases_queue_entry(scenario):
    from threading import Thread

    plugin = scenario.plugin
    assert plugin.add_task(str(scenario.source), TaskSource.EVENT, str(scenario.target))
    recorded = Event()
    save_data = plugin.save_data
    attempts = 0

    def save_after_transient_failure(key, value):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary storage failure")
        save_data(key, value)
        recorded.set()

    plugin.save_data = save_after_transient_failure
    plugin._consumer_thread = Thread(target=plugin._consume_tasks, daemon=True)
    plugin._consumer_thread.start()
    try:
        assert recorded.wait(timeout=3)
    finally:
        plugin.stop_service()
    assert all(task.status == TaskStatus.FAILED for task in plugin.load_tasks().values())
    assert plugin._pending_tasks == {}
