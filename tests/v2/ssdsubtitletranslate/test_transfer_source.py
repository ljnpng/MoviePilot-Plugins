import copy
import queue
from datetime import datetime
from pathlib import Path
from threading import Event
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
    plugin._task_queue = queue.Queue()
    plugin._current_processing_task = None
    plugin._consumer_thread = None
    plugin._running = True
    plugin._listen_transfer_event = True
    plugin._source_directory = downloads
    plugin._file_size = 0
    plugin._translate_zh = True
    plugin._translate_preference = "english_first"
    plugin._enable_asr = False
    plugin._auto_detect_language = False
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
    transfer = SimpleNamespace(success=True, transfer_type="copy", target_item=target_item,
                               file_list_new=[str(target)])
    event = SimpleNamespace(event_data={"fileitem": source_item, "transferinfo": transfer,
                                       "mediainfo": SimpleNamespace(original_language="en")})
    return SimpleNamespace(plugin=plugin, source=source, target=target, downloads=downloads,
                           media=media, event=event, transfer=transfer, saved=saved)


def english_subtitle(scenario):
    subtitle = scenario.source.with_suffix(".en.srt")
    subtitle.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n", encoding="utf8")
    return subtitle


def mock_metadata(monkeypatch):
    metadata = Mock(return_value={"streams": [{"codec_type": "audio", "tags": {"language": "eng"}}]})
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


@pytest.mark.parametrize("reason", ["disabled", "automatic_off", "move", "failed", "remote_source", "remote_target", "missing_source", "missing_target", "missing_source_item"])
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
    assert all(call.args == (str(scenario.source),) for call in metadata.call_args_list)
    assert metadata.call_count == 2
    translated = scenario.target.with_suffix(".zh.机翻.srt").read_text()
    assert "你好\nHello" in translated
    assert scenario.target.with_suffix(".zh.机翻.srt").stat().st_mode & 0o777 == 0o644
    assert scenario.source.with_suffix(".zh.机翻.srt").stat().st_mode & 0o777 == 0o644
    assert external.read_text().endswith("Hello\n")
    assert not scenario.target.with_suffix(".en.srt").exists()
    assert not list(scenario.media.glob(".autosub-*"))


def test_audio_extraction_also_reads_only_ssd_video(scenario, monkeypatch, tmp_path):
    import tempfile

    temporary_audio = tmp_path / "audio"
    temporary_audio.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary_audio))
    metadata = mock_metadata(monkeypatch)
    extracted = Mock(return_value=True)
    monkeypatch.setattr(Ffmpeg, "extract_wav_from_video", extracted)

    def recognize(language, audio_file):
        Path(f"{audio_file}.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n")
        return True, "en"

    scenario.plugin._enable_asr = True
    scenario.plugin._SsdSubtitleTranslate__do_speech_recognition = recognize
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.COMPLETED
    assert extracted.call_args.args[0] == str(scenario.source)
    assert all(call.args == (str(scenario.source),) for call in metadata.call_args_list)
    assert scenario.target.with_suffix(".zh.机翻.srt").exists()


def test_missing_ssd_file_never_falls_back_to_hdd(scenario, monkeypatch):
    scenario.source.unlink()
    metadata = mock_metadata(monkeypatch)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    metadata.assert_not_called()
    scenario.plugin._openai.translate_to_zh.assert_not_called()


def test_existing_chinese_subtitle_skips_translation(scenario, monkeypatch):
    scenario.source.with_suffix(".zh.srt").write_text("已有中文字幕")
    metadata = mock_metadata(monkeypatch)
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.IGNORED
    metadata.assert_not_called()
    scenario.plugin._openai.translate_to_zh.assert_not_called()


def test_manual_processing_uses_successful_copy_history(scenario, monkeypatch):
    history = SimpleNamespace(status=True, mode="copy", src_storage="local", dest_storage="local", dest=str(scenario.target))
    lookup = Mock(return_value=history)
    monkeypatch.setattr("app.plugins.ssdsubtitletranslate.TransferHistoryOper", lambda: SimpleNamespace(get_by_src=lookup))
    scenario.plugin._listen_transfer_event = False
    scenario.plugin._run_at_once([str(scenario.source)])
    task = scenario.plugin._task_queue.get_nowait()
    assert task.source == TaskSource.MANUAL
    assert task.target_video == str(scenario.target)
    lookup.assert_called_once_with(str(scenario.source), storage="local")


def test_manual_processing_without_copy_history_is_skipped(scenario, monkeypatch):
    monkeypatch.setattr("app.plugins.ssdsubtitletranslate.TransferHistoryOper", lambda: SimpleNamespace(get_by_src=lambda *args, **kwargs: None))
    scenario.plugin._run_at_once([str(scenario.source)])
    assert scenario.plugin._task_queue.empty()


def test_conflicting_subtitle_is_preserved_and_manual_retry_reuses_translation(scenario):
    output = scenario.source.with_suffix(".zh.机翻.srt")
    output.write_text("你好\nHello")
    destination = scenario.target.with_suffix(".zh.机翻.srt")
    destination.write_text("existing subtitle")
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.FAILED
    assert destination.read_text() == "existing subtitle"
    destination.unlink()
    status = scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target))
    assert status == TaskStatus.COMPLETED
    assert destination.read_text() == output.read_text()
    scenario.plugin._openai.translate_to_zh.assert_not_called()


def test_raw_generation_publishes_original_language_subtitle(scenario, monkeypatch):
    scenario.plugin._translate_zh = False
    generated = english_subtitle(scenario)
    scenario.plugin._SsdSubtitleTranslate__target_subtitle_exists = Mock(return_value=False)
    scenario.plugin._SsdSubtitleTranslate__generate_subtitle = Mock(return_value=(True, "en", generated))
    assert scenario.plugin._SsdSubtitleTranslate__process_autosub(str(scenario.source), str(scenario.target)) == TaskStatus.COMPLETED
    assert scenario.target.with_suffix(".en.srt").read_bytes() == generated.read_bytes()


def test_subtitle_publication_rejects_unrelated_file(scenario):
    unrelated = scenario.downloads / "Other.zh.srt"
    unrelated.write_text("wrong video")
    with pytest.raises(ValueError, match="不属于"):
        publish_subtitle(unrelated, scenario.source, scenario.target)


def test_historical_tasks_without_destination_can_still_be_displayed(scenario):
    task = TaskItem(task_id="old", video_file=str(scenario.source), source=TaskSource.MANUAL, add_time=datetime.now())
    payload = scenario.plugin._serialize_task(task)
    payload.pop("target_video")
    scenario.saved["tasks"] = {"old": payload}
    assert scenario.plugin.load_tasks()["old"].target_video is None
    assert scenario.plugin.get_page()
