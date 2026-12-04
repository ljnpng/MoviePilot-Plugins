import codecs
import copy
import os
import queue
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from functools import lru_cache
from threading import Event
from typing import Any
from uuid import uuid4

import iso639
import srt
from lxml import etree

from app.core.config import settings
from app.core.event import Event as MPEvent, eventmanager
from app.db.transferhistory_oper import TransferHistoryOper
from app.log import logger
from app.plugins import _PluginBase
from app.plugins.ssdsubtitletranslate.ffmpeg import Ffmpeg
from app.plugins.ssdsubtitletranslate.subtitle_output import SUBTITLE_FILE_MODE, publish_subtitle
from app.plugins.ssdsubtitletranslate.translate.openai_translate import OpenAi
from app.schemas.types import EventType, NotificationType


CHINESE_LANG_TAGS = frozenset({
    "zh", "chi", "zho", "zh-cn", "zh-tw", "zh-hk", "zh-sg",
    "zh-hans", "zh-hant", "chs", "cht", "zhs", "zht",
    "zhong", "simp", "trad", "sc", "tc", "cn",
})
ENGLISH_LANG_TAGS = frozenset({"en", "eng"})
METADATA_FLAGS = frozenset({"default", "forced", "foreign", "sdh", "cc", "hi", "机翻"})
ALL_SUBTITLE_EXTENSIONS = frozenset({".srt", ".sub", ".ass", ".ssa", ".vtt"})
IMAGE_SUBTITLE_CODECS = frozenset({"dvd_subtitle", "dvb_subtitle", "hdmv_pgs_subtitle"})
SENTENCE_END_TOKENS = (".", "!", "?", "。", "！", "？", '。"', '！"', '？"', '."', '!"', '?"')
NOISY_SUBTITLE_PAIRS = (("(", ")"), ("[", "]"), ("{", "}"), ("【", "】"), ("♪", "♪"), ("♫", "♫"), ("♪♪", "♪♪"))
TRANSLATED_SUFFIX = ".zh.机翻.srt"
NOTIFICATION_TITLE = "【双语译幕】"


def _parse_int(value: Any, default: int, minimum: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return max(minimum, int(value))
    except (TypeError, ValueError):
        return default


@lru_cache(maxsize=256)
def _normalize_lang_code(tag: str | None) -> str | None:
    """将常见语言标记（ISO-639、BCP-47、中文字幕常见缩写）规范为 ISO 639-1 代码。"""
    if not tag or not isinstance(tag, str):
        return None
    cleaned = tag.strip().lower().replace("_", "-")
    if not cleaned:
        return None
    if cleaned in CHINESE_LANG_TAGS:
        return "zh"
    candidates = [cleaned]
    if "-" in cleaned:
        candidates.append(cleaned.split("-", 1)[0])
    for candidate in candidates:
        try:
            code = iso639.to_iso639_1(candidate)
        except iso639.NonExistentLanguageError:
            continue
        if code:
            return code.lower()
    return None


class UserInterruptException(Exception):
    """用户中断当前任务的异常。"""


class TaskSource(StrEnum):
    MANUAL = "manual"
    EVENT = "event"


class TaskStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    IGNORED = "ignored"
    FAILED = "failed"


@dataclass(slots=True)
class TaskItem:
    task_id: str
    video_file: str
    source: TaskSource
    add_time: datetime
    status: TaskStatus = TaskStatus.PENDING
    complete_time: datetime | None = None
    target_video: str | None = None


class SsdSubtitleTranslate(_PluginBase):
    # 插件名称
    plugin_name = "双语译幕"
    # 插件描述
    plugin_desc = "视频 copy 入库后从源目录读取现有字幕，翻译为双语 SRT 并单独写入媒体库。"
    # 插件图标
    plugin_icon = "autosubtitles.jpeg"
    # 主题色
    plugin_color = "#2C4F7E"
    # 插件版本
    plugin_version = "1.2.0"
    # 插件作者
    plugin_author = "ljnpng (based on TimoYoung)"
    # 作者主页
    author_url = "https://github.com/ljnpng"
    # 插件配置项ID前缀
    plugin_config_prefix = "ssdsubtitletranslate"
    # 加载顺序
    plugin_order = 14
    # 可使用的用户级别
    auth_level = 1

    # 运行时状态与配置属性
    _tasks: dict[str, TaskItem] | None = None
    _task_queue: queue.Queue | None = None
    _consumer_thread: threading.Thread | None = None
    _current_processing_task: TaskItem | None = None
    _running: bool = False
    _event: Event
    _stop_timeout: float = 10.0
    _enabled: bool = False
    _clear_history: bool = False
    _listen_transfer_event: bool = True
    _source_directory: Path = Path("/downloads")
    _send_notify: bool = False
    _translate_preference: str = "english_first"
    _run_now: bool = False
    _path_list: list[str]
    _file_size: int = 10
    _translate_zh: bool = False
    _openai: OpenAi | None = None
    _enable_batch: bool = True
    _batch_size: int = 10
    _context_window: int = 5
    _max_retries: int = 3
    _enable_merge: bool = False

    def __init__(self):
        super().__init__()
        self._tasks = None
        self._tasks_lock = threading.RLock()
        self._pending_tasks: dict[tuple[str, str], str] = {}
        self._event = Event()
        self._path_list = []

    def init_plugin(self, config=None):
        if not config:
            return
        self.stop_service()
        self._tasks = self.load_tasks()
        self._enabled = bool(config.get("enabled", False))
        self._clear_history = bool(config.get("clear_history", False))
        self._listen_transfer_event = bool(config.get("listen_transfer_event", True))
        self._source_directory = Path((config.get("source_directory") or "/downloads").strip())
        self._run_now = bool(config.get("run_now", False))
        self._path_list = []
        if self._run_now:
            raw_paths = (config.get("path_list") or "").splitlines()
            self._path_list = list(dict.fromkeys(line.strip() for line in raw_paths if line.strip()))
        self._send_notify = bool(config.get("send_notify", False))
        self._file_size = _parse_int(config.get("file_size"), default=10, minimum=0)
        self._translate_preference = config.get("translate_preference") or "english_first"
        self._translate_zh = bool(config.get("translate_zh", False))

        if self._translate_zh and not self._init_translator(config):
            return

        if self._clear_history:
            config["clear_history"] = False
            self.update_config(config)
            self.clear_tasks()

        if not self._enabled:
            self.stop_service()
            return

        logger.info("双语译幕服务已启动")
        if not self._running:
            stop_event = Event()
            task_queue: queue.Queue = queue.Queue()
            translator = self._openai
            self._event = stop_event
            self._task_queue = task_queue
            self._consumer_thread = threading.Thread(
                target=self._consume_tasks,
                args=(stop_event, task_queue, translator),
                daemon=True,
            )
            self._consumer_thread.start()
            self._running = True
            logger.info("双语译幕任务队列已启动")

        if self._run_now:
            config["run_now"] = False
            self.update_config(config)
            logger.info("立即执行手动字幕任务")
            self._run_at_once(path_list=self._path_list)

    def _init_translator(self, config: dict) -> bool:
        use_chatgpt = bool(config.get("use_chatgpt", True))
        if use_chatgpt:
            chatgpt = self.get_config("ChatGPT")
            if not chatgpt:
                logger.error("翻译依赖于 ChatGPT 插件配置，请先完成配置")
                return False
            openai_key_str = chatgpt.get("openai_key")
            if not openai_key_str:
                logger.error("请先在 ChatGPT 插件中配置 openai_key")
                return False
            keys = [key.strip() for key in openai_key_str.split(",") if key.strip()]
            if not keys:
                logger.error("ChatGPT 插件中的 openai_key 为空")
                return False
            openai_key = keys[0]
            openai_url = chatgpt.get("openai_url") or "https://api.openai.com"
            openai_proxy = bool(chatgpt.get("proxy"))
            openai_model = chatgpt.get("model") or "gpt-3.5-turbo"
            compatible = bool(chatgpt.get("compatible"))
        else:
            openai_key = (config.get("openai_key") or "").strip()
            if not openai_key:
                logger.error("未配置 API 密钥，无法启用中文翻译")
                return False
            openai_url = config.get("openai_url") or "https://api.openai.com"
            openai_proxy = bool(config.get("openai_proxy", False))
            openai_model = config.get("openai_model") or "gpt-3.5-turbo"
            compatible = bool(config.get("compatible", False))

        self._openai = OpenAi(
            api_key=openai_key,
            api_url=openai_url,
            proxy=settings.PROXY if openai_proxy else None,
            model=openai_model,
            compatible=compatible,
        )
        self._enable_batch = bool(config.get("enable_batch", True))
        self._batch_size = _parse_int(config.get("batch_size"), default=10, minimum=1)
        self._context_window = _parse_int(config.get("context_window"), default=5, minimum=0)
        self._max_retries = _parse_int(config.get("max_retries"), default=3, minimum=0)
        self._enable_merge = bool(config.get("enable_merge", False))
        return True

    def load_tasks(self) -> dict[str, TaskItem]:
        raw_tasks = self.get_data("tasks") or {}
        tasks: dict[str, TaskItem] = {}
        for task_id, task_dict in raw_tasks.items():
            try:
                tasks[task_id] = TaskItem(
                    task_id=task_dict["task_id"],
                    video_file=task_dict["video_file"],
                    source=TaskSource(task_dict["source"]),
                    add_time=datetime.fromisoformat(task_dict["add_time"]),
                    status=TaskStatus(task_dict["status"]),
                    target_video=task_dict.get("target_video"),
                    complete_time=(
                        datetime.fromisoformat(task_dict["complete_time"])
                        if task_dict.get("complete_time")
                        else None
                    ),
                )
            except Exception as err:
                logger.error(f"恢复任务失败：{err}")
        return tasks

    @staticmethod
    def _serialize_task(task: TaskItem) -> dict:
        return {
            "task_id": task.task_id,
            "video_file": task.video_file,
            "target_video": task.target_video,
            "source": task.source.value,
            "add_time": task.add_time.isoformat() if task.add_time else None,
            "status": task.status.value,
            "complete_time": task.complete_time.isoformat() if task.complete_time else None,
        }

    def save_tasks(self):
        with self._tasks_lock:
            if self._tasks is None:
                return
            tasks_dict = {task_id: self._serialize_task(task) for task_id, task in self._tasks.items()}
            self.save_data("tasks", tasks_dict)

    def add_task(self, video_file: str, source: TaskSource, target_video: str | None = None) -> bool:
        """添加新任务到队列，校验源视频与媒体库目标路径；重复任务自动跳过。"""
        try:
            video_file = str(self._source_video_path(video_file))
            if target_video is None:
                history = TransferHistoryOper().get_by_src(video_file, storage="local")
                if (
                    not history
                    or not history.status
                    or history.mode != "copy"
                    or history.src_storage != "local"
                    or history.dest_storage != "local"
                ):
                    raise ValueError("未找到本地 copy 整理成功记录")
                target_video = history.dest
            target_video = str(self._target_video_path(video_file, target_video))
        except (OSError, ValueError, TypeError) as error:
            logger.warning(f"不添加字幕任务：{error}")
            return False

        task = TaskItem(
            task_id=str(uuid4()),
            video_file=video_file,
            source=source,
            add_time=datetime.now(),
            target_video=target_video,
        )

        with self._tasks_lock:
            if not self._running or self._task_queue is None:
                return False
            key = (video_file, target_video)
            if key in self._pending_tasks:
                logger.info(f"任务已存在，跳过添加：{video_file}")
                return False
            self._pending_tasks[key] = task.task_id
            self._tasks[task.task_id] = task
            try:
                self.save_tasks()
            except Exception:
                del self._pending_tasks[key]
                del self._tasks[task.task_id]
                raise
            self._task_queue.put(task)
        logger.info(f"加入任务队列：{video_file}")
        return True

    def clear_tasks(self):
        with self._tasks_lock:
            self._tasks = {
                task_id: task
                for task_id, task in self._tasks.items()
                if task.status in (TaskStatus.PENDING, TaskStatus.IN_PROGRESS)
            }
            self.save_tasks()
        logger.info("历史任务记录已清除")

    def _consume_tasks(
        self,
        stop_event: Event | None = None,
        task_queue: queue.Queue | None = None,
        translator: OpenAi | None = None,
    ):
        active_event = stop_event or self._event
        active_queue = task_queue or self._task_queue
        active_translator = translator if translator is not None else self._openai

        try:
            while not active_event.is_set():
                try:
                    task = active_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                if task is None:
                    active_queue.task_done()
                    continue

                if active_event.is_set():
                    active_queue.task_done()
                    break

                try:
                    with self._tasks_lock:
                        if active_event.is_set():
                            break
                        self._current_processing_task = task
                        task.status = TaskStatus.IN_PROGRESS
                        self._tasks[task.task_id] = task
                        self.save_tasks()
                    logger.info(f"开始处理任务 {task.task_id}：{task.video_file}")
                    status = self.__process_autosub(
                        task.video_file,
                        task.target_video,
                        stop_event=active_event,
                        translator=active_translator,
                    )
                    with self._tasks_lock:
                        if active_event.is_set():
                            break
                        task.status = status
                        task.complete_time = datetime.now()
                        self._tasks[task.task_id] = task
                        self.save_tasks()
                except Exception as err:
                    logger.error(f"消费任务时发生异常：{err}")
                    logger.error(traceback.format_exc())
                    with self._tasks_lock:
                        if not active_event.is_set():
                            task.status = TaskStatus.FAILED
                            task.complete_time = datetime.now()
                            try:
                                self.save_tasks()
                            except Exception as save_error:
                                logger.error(f"保存失败任务状态失败：{save_error}")
                finally:
                    with self._tasks_lock:
                        if self._current_processing_task is task:
                            self._current_processing_task = None
                        key = (task.video_file, task.target_video)
                        if self._pending_tasks.get(key) == task.task_id:
                            del self._pending_tasks[key]
                    active_queue.task_done()
        finally:
            if active_translator is not None:
                active_translator.close()
            logger.info("任务消费线程已退出")

    def _source_video_path(self, video_file) -> Path:
        video = Path(video_file)
        if not video.is_absolute() or not self._source_directory.is_absolute():
            raise ValueError("源视频目录和视频路径必须是绝对路径")
        video = video.resolve()
        if not video.is_relative_to(self._source_directory.resolve()):
            raise ValueError(f"源视频不在源视频目录内：{video}")
        if video.suffix.lower() not in settings.RMT_MEDIAEXT or not video.is_file():
            raise ValueError(f"源视频不存在或类型不支持：{video}")
        return video

    @staticmethod
    def _target_video_path(video_file, target_video) -> Path:
        if not target_video:
            raise ValueError("缺少媒体库视频路径")
        target = Path(target_video)
        if not target.is_absolute():
            raise ValueError("媒体库视频路径必须是绝对路径")
        target = target.resolve()
        if target == Path(video_file).resolve() or not target.is_file():
            raise ValueError(f"媒体库视频不存在或与源视频相同：{target}")
        return target

    @eventmanager.register(EventType.TransferComplete)
    def on_transfer_complete(self, event: MPEvent):
        """监听本地 copy 整理完成事件，始终从源目录读取视频与字幕。"""
        if not self._running or not self._listen_transfer_event or not event:
            return
        item = event.event_data or {}
        media = item.get("mediainfo")
        if media and _normalize_lang_code(media.original_language) == "zh":
            return
        source = item.get("fileitem")
        transfer = item.get("transferinfo")
        if not source or not transfer or not transfer.success or transfer.transfer_type != "copy":
            return
        target = transfer.target_item
        if source.storage != "local" or not target or target.storage != "local":
            return
        self.add_task(source.path, TaskSource.EVENT, target.path)

    def _run_at_once(self, path_list: list[str]):
        source_directory = self._source_directory.resolve()
        for value in path_list:
            path = Path(value)
            if not path.is_absolute() or not path.exists():
                logger.warning(f"目录或文件无效，跳过处理：{path}")
                continue
            path = path.resolve()
            if not path.is_relative_to(source_directory):
                logger.warning(f"手动处理路径不在源目录内：{path}")
                continue
            if path.is_dir():
                for video_file in self.__get_library_files(path):
                    self.add_task(video_file, TaskSource.MANUAL)
            elif path.suffix.lower() in settings.RMT_MEDIAEXT:
                self.add_task(str(path), TaskSource.MANUAL)

    def _notify(self, message: str):
        if self._send_notify:
            self.post_message(mtype=NotificationType.Plugin, title=NOTIFICATION_TITLE, text=message)

    def __process_autosub(
        self,
        video_file,
        target_video,
        stop_event: Event | None = None,
        translator: OpenAi | None = None,
    ) -> TaskStatus:
        if not video_file:
            return TaskStatus.FAILED
        active_event = stop_event or self._event
        active_translator = translator if translator is not None else self._openai
        start_time = time.time()
        file_path, _ = os.path.splitext(video_file)
        file_name = os.path.basename(video_file)

        try:
            if active_event.is_set():
                raise UserInterruptException("用户中断当前任务")
            self._source_video_path(video_file)
            self._target_video_path(video_file, target_video)
            if os.path.getsize(video_file) < self._file_size * 1024 * 1024:
                return TaskStatus.IGNORED

            # 上次已翻译但投放失败时直接复用现有双语字幕，不重复消耗接口额度。
            translated_subtitle = Path(f"{file_path}{TRANSLATED_SUFFIX}")
            if self._translate_zh and translated_subtitle.is_file():
                if not translated_subtitle.resolve().is_relative_to(self._source_directory.resolve()):
                    raise ValueError("缓存字幕不在源目录内")
                cached_subtitles = self.__load_srt(str(translated_subtitle))
                if not cached_subtitles or any("[翻译失败]" in cue.content for cue in cached_subtitles):
                    raise ValueError("缓存字幕为空或包含失败译文，拒绝投放")
                if active_event.is_set():
                    raise UserInterruptException("用户中断当前任务")
                publish_subtitle(translated_subtitle, video_file, target_video)
                return TaskStatus.COMPLETED

            logger.info(f"开始处理文件：{video_file}")
            subtitle_files = self.__subtitle_files(video_file)
            exists, video_meta = self.__check_target_subtitle_exists(video_file, subtitle_files)
            if exists:
                logger.warning(f"目标语言字幕已存在，跳过处理：{video_file}")
                return TaskStatus.IGNORED

            if video_meta is None:
                return TaskStatus.FAILED
            ret, lang, source_sub_path = self.__select_source_subtitle(
                video_file, file_path, video_meta, subtitle_files,
            )
            if not ret:
                self._notify(f"媒体：{file_name}\n未找到可用字幕，已跳过")
                return TaskStatus.FAILED

            if self._translate_zh:
                logger.info(f"开始翻译字幕为双语中文：{source_sub_path}")
                self.__translate_zh_subtitle(
                    lang,
                    source_sub_path,
                    str(translated_subtitle),
                    stop_event=active_event,
                    translator=active_translator,
                )
                logger.info(f"翻译字幕完成：{translated_subtitle.name}")

            if active_event.is_set():
                raise UserInterruptException("用户中断当前任务")

            output = str(translated_subtitle) if self._translate_zh else source_sub_path
            destination = publish_subtitle(output, video_file, target_video)
            logger.info(f"字幕已写入媒体库：{destination}")

            elapsed = round(time.time() - start_time, 2)
            lines = [f"媒体：{file_name}", "状态：处理完成", f"源字幕语言：{lang}"]
            if self._translate_zh:
                lines.append("输出：中英/双语字幕 (zh)")
            lines.append(f"耗时：{elapsed} 秒")
            message = "\n".join(lines)
            logger.info(f"双语译幕处理完成：\n{message}")
            self._notify(message)
            return TaskStatus.COMPLETED
        except UserInterruptException:
            logger.info(f"任务已中断：{video_file}")
            return TaskStatus.FAILED
        except Exception as err:
            logger.error(f"双语译幕处理异常：{err}")
            elapsed = round(time.time() - start_time, 2)
            self._notify(f"媒体：{file_name}\n状态：处理失败\n耗时：{elapsed} 秒")
            logger.error(traceback.format_exc())
            return TaskStatus.FAILED

    def __check_target_subtitle_exists(
        self, video_file: str, subtitle_files: tuple[str, ...],
    ) -> tuple[bool, dict | None]:
        """检查源视频是否已有目标语言外挂或内嵌字幕，顺带返回复用的视频元数据。"""
        if not self._translate_zh:
            return False, Ffmpeg.get_video_metadata(video_file)
        prefer_langs = {"zh"}
        strict = True

        exist, _, _ = self.__external_subtitle_exists(video_file, subtitle_files, prefer_langs, strict=strict)
        if exist:
            return True, None

        video_meta = Ffmpeg.get_video_metadata(video_file)
        if not video_meta:
            return False, None

        ret, _, subtitle_lang = self.__get_video_prefer_subtitle(
            video_meta,
            prefer_lang=prefer_langs,
            only_srt=False,
        )
        if ret and (prefer_langs is None or subtitle_lang in prefer_langs):
            return True, video_meta
        return False, video_meta

    def __select_source_subtitle(
        self,
        video_file: str,
        subtitle_prefix: str,
        video_meta: dict,
        subtitle_files: tuple[str, ...],
    ) -> tuple[bool, str | None, str | None]:
        """从源视频同目录外挂 SRT 或内嵌文本字幕中选取翻译来源。"""
        if self._translate_preference == "english_only":
            prefer_subtitle_langs = {"en"}
            strict = True
        elif self._translate_preference == "english_first":
            prefer_subtitle_langs = {"en"}
            strict = False
        else:
            strict = False
            _, _, audio_lang = self.__get_video_prefer_audio(video_meta)
            normalized_audio = _normalize_lang_code(audio_lang)
            prefer_subtitle_langs = {normalized_audio} if normalized_audio else {"en"}

        logger.info(f"按偏好语言 {sorted(prefer_subtitle_langs)} 匹配外挂 SRT 与内嵌文本字幕")
        external_sub_exist, external_sub_lang, external_sub_name = self.__external_subtitle_exists(
            video_file,
            subtitle_files,
            prefer_subtitle_langs,
            only_srt=True,
            strict=strict,
        )
        inner_sub_exist, subtitle_index, inner_sub_lang = self.__get_video_prefer_subtitle(
            video_meta,
            prefer_subtitle_langs,
            strict=strict,
            only_srt=True,
        )

        video_dir = os.path.dirname(video_file)
        external_sub_path = os.path.join(video_dir, external_sub_name) if external_sub_name else None

        extract_subtitle = False
        if self._translate_preference == "english_only":
            if external_sub_exist:
                logger.info(f"命中外挂字幕 ({external_sub_lang})：{external_sub_name}")
                return True, external_sub_lang, external_sub_path
            if inner_sub_exist:
                logger.info(f"命中内嵌字幕 ({inner_sub_lang})，准备提取")
                extract_subtitle = True
        else:
            if external_sub_exist and external_sub_lang in prefer_subtitle_langs:
                logger.info(f"命中偏好外挂字幕 ({external_sub_lang})：{external_sub_name}")
                return True, external_sub_lang, external_sub_path
            if inner_sub_exist and inner_sub_lang in prefer_subtitle_langs:
                logger.info(f"命中偏好内嵌字幕 ({inner_sub_lang})，准备提取")
                extract_subtitle = True
            elif external_sub_exist:
                logger.info(f"命中备选外挂字幕 ({external_sub_lang})：{external_sub_name}")
                return True, external_sub_lang, external_sub_path
            elif inner_sub_exist:
                logger.info(f"命中备选内嵌字幕 ({inner_sub_lang})，准备提取")
                extract_subtitle = True

        if not extract_subtitle:
            logger.info("未找到可用的外挂 SRT 或内嵌文本字幕，跳过处理")
            return False, None, None

        lang_code = inner_sub_lang or "und"
        extracted_sub_path = f"{subtitle_prefix}.{lang_code}.srt"
        if not Ffmpeg.extract_subtitle_from_video(video_file, extracted_sub_path, subtitle_index):
            return False, None, None
        if not Path(extracted_sub_path).is_file():
            logger.error(f"内嵌字幕提取后文件不存在：{extracted_sub_path}")
            return False, None, None
        logger.info(f"内嵌字幕提取完成：{extracted_sub_path}")
        return True, lang_code, extracted_sub_path

    @staticmethod
    def __get_library_files(in_path: Path):
        for root, _, files in in_path.walk():
            for filename in files:
                video = root / filename
                if video.suffix.lower() in settings.RMT_MEDIAEXT:
                    yield str(video)

    @staticmethod
    def __load_srt(file_path: str) -> list[srt.Subtitle]:
        """读取 SRT 文件，仅在存在 UTF-16 BOM 时按 UTF-16 解码，其余兼容 UTF-8 BOM 与 GB18030。"""
        raw = Path(file_path).read_bytes()
        if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            srt_text = raw.decode("utf-16")
        else:
            for encoding in ("utf-8-sig", "gb18030"):
                try:
                    srt_text = raw.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("字幕编码不受支持，需要 UTF-8、UTF-16 BOM 或 GB18030")
        return list(srt.parse(srt_text))

    @staticmethod
    def __save_srt(file_path: str, srt_data: list[srt.Subtitle]):
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf8", dir=Path(file_path).parent,
            prefix=".autosub-", suffix=".tmp", delete_on_close=False,
        ) as stream:
            stream.write(srt.compose(srt_data))
            stream.flush()
            os.fchmod(stream.fileno(), SUBTITLE_FILE_MODE)
            os.replace(stream.name, file_path)

    @staticmethod
    def _flatten_text(content: str) -> str:
        return " ".join(line.strip() for line in content.splitlines() if line.strip())

    def __merge_srt(self, subtitle_data: list[srt.Subtitle]) -> list[srt.Subtitle]:
        """将按短句拆分的英文字幕合并为完整句子，便于大模型理解上下文。"""
        subtitle_data = copy.deepcopy(subtitle_data)
        merged_subtitle: list[srt.Subtitle] = []
        sentence_end = True

        for item in subtitle_data:
            content = self._flatten_text(item.content)
            if content:
                parsed = etree.HTML(content)
                if parsed is not None:
                    content = parsed.xpath("string(.)").strip()
            if not content:
                continue
            item.content = content

            if self.__is_noisy_subtitle(content):
                merged_subtitle.append(item)
                sentence_end = True
                continue

            if not merged_subtitle or sentence_end:
                merged_subtitle.append(item)
            else:
                merged_subtitle[-1].content = f"{merged_subtitle[-1].content} {content}"
                merged_subtitle[-1].end = item.end

            if content.endswith(SENTENCE_END_TOKENS) or len(merged_subtitle[-1].content) > 80:
                sentence_end = True
            else:
                sentence_end = False

        return merged_subtitle

    @staticmethod
    def __get_video_prefer_audio(video_meta: dict, prefer_lang=None) -> tuple[bool, int | None, str | None]:
        if isinstance(prefer_lang, str) and prefer_lang:
            prefer_langs = {_normalize_lang_code(prefer_lang) or prefer_lang.lower()}
        elif prefer_lang:
            prefer_langs = {_normalize_lang_code(lang) or str(lang).lower() for lang in prefer_lang}
        else:
            prefer_langs = None

        audio_lang = None
        audio_index = None
        audio_streams = (s for s in video_meta.get("streams", []) if s.get("codec_type") == "audio")
        for index, stream in enumerate(audio_streams):
            stream_lang = stream.get("tags", {}).get("language", "und")
            if audio_index is None:
                audio_index = index
                audio_lang = stream_lang
            if stream.get("disposition", {}).get("default"):
                audio_index = index
                audio_lang = stream_lang
            if prefer_langs and (_normalize_lang_code(stream_lang) in prefer_langs or stream_lang in prefer_langs):
                audio_index = index
                audio_lang = stream_lang
                break

        if audio_index is None:
            logger.debug("视频中未检测到音轨")
            return False, None, None

        logger.debug(f"选中音轨信息：index={audio_index}, lang={audio_lang}")
        return True, audio_index, audio_lang

    @staticmethod
    def __get_video_prefer_subtitle(
        video_meta: dict,
        prefer_lang=None,
        strict: bool = False,
        only_srt: bool = True,
    ) -> tuple[bool, int | None, str | None]:
        """获取视频内嵌首选字幕，优先级：偏好语言 > 默认轨 > 首个字幕轨。"""
        if isinstance(prefer_lang, str) and prefer_lang:
            prefer_langs = {_normalize_lang_code(prefer_lang) or prefer_lang.lower()}
        elif prefer_lang:
            prefer_langs = {_normalize_lang_code(lang) or str(lang).lower() for lang in prefer_lang}
        else:
            prefer_langs = None

        subtitle_lang = None
        subtitle_index = None
        subtitle_score = 0
        subtitle_streams = (s for s in video_meta.get("streams", []) if s.get("codec_type") == "subtitle")

        for index, stream in enumerate(subtitle_streams):
            if stream.get("disposition", {}).get("forced"):
                continue
            if only_srt and ("width" in stream or stream.get("codec_name") in IMAGE_SUBTITLE_CODECS):
                continue

            cur_is_default = bool(stream.get("disposition", {}).get("default"))
            raw_lang = stream.get("tags", {}).get("language")
            cur_lang = _normalize_lang_code(raw_lang)

            cur_score = 0
            if prefer_langs and cur_lang in prefer_langs:
                cur_score += 4
            if cur_is_default:
                cur_score += 2
            if subtitle_index is None:
                cur_score += 1
                subtitle_lang, subtitle_index, subtitle_score = cur_lang, index, cur_score
            elif cur_score > subtitle_score:
                subtitle_lang, subtitle_index, subtitle_score = cur_lang, index, cur_score

        if subtitle_index is None:
            logger.debug("未检测到可用内嵌字幕")
            return False, None, None
        if strict and prefer_langs and subtitle_lang not in prefer_langs:
            logger.debug("严格模式下未找到偏好语言的内嵌字幕")
            return False, None, None
        logger.debug(f"命中内嵌字幕：index={subtitle_index}, lang={subtitle_lang}, score={subtitle_score}")
        return True, subtitle_index, subtitle_lang

    @staticmethod
    def __is_noisy_subtitle(content: str) -> bool:
        return any(content.startswith(left) and content.endswith(right) for left, right in NOISY_SUBTITLE_PAIRS)

    def __get_context(self, all_subs: list[srt.Subtitle], target_indices: list[int], is_batch: bool) -> str:
        min_idx = max(0, min(target_indices) - self._context_window)
        max_idx = (
            min(len(all_subs) - 1, max(target_indices) + self._context_window)
            if is_batch
            else min(target_indices)
        )
        lines = []
        target_set = set(target_indices)
        for idx in range(min_idx, max_idx + 1):
            marker = "[待译]" if idx in target_set else ""
            lines.append(f"{marker}{self._flatten_text(all_subs[idx].content)}")
        return "\n".join(lines)

    def __translate_to_zh(
        self,
        text: str,
        context: str | None = None,
        stop_event: Event | None = None,
        translator: OpenAi | None = None,
    ) -> tuple[bool, str]:
        active_event = stop_event or self._event
        active_translator = translator if translator is not None else self._openai
        if active_event.is_set():
            raise UserInterruptException("用户中断当前任务")
        result = active_translator.translate_to_zh(
            text,
            context,
            max_retries=self._max_retries,
            stop_event=active_event,
        )
        if active_event.is_set():
            raise UserInterruptException("用户中断当前任务")
        return result

    def __process_items(
        self,
        all_subs: list[srt.Subtitle],
        start_idx: int,
        items: list[srt.Subtitle],
        stop_event: Event | None = None,
        translator: OpenAi | None = None,
    ) -> list[srt.Subtitle]:
        if self._enable_batch and len(items) > 1:
            return self.__process_batch(all_subs, start_idx, items, stop_event=stop_event, translator=translator)
        return [
            self.__process_single(all_subs, start_idx + offset, item, stop_event=stop_event, translator=translator)
            for offset, item in enumerate(items)
        ]

    def __process_batch(
        self,
        all_subs: list[srt.Subtitle],
        start_idx: int,
        batch: list[srt.Subtitle],
        stop_event: Event | None = None,
        translator: OpenAi | None = None,
    ) -> list[srt.Subtitle]:
        indices = list(range(start_idx, start_idx + len(batch)))
        context = self.__get_context(all_subs, indices, is_batch=True) if self._context_window > 0 else None
        flattened_lines = [self._flatten_text(item.content) for item in batch]
        batch_text = "\n".join(flattened_lines)

        ret, result = self.__translate_to_zh(
            batch_text,
            context,
            stop_event=stop_event,
            translator=translator,
        )
        if not ret:
            raise RuntimeError(result)

        try:
            translated = [line.strip() for line in result.splitlines() if line.strip()]
            if len(translated) != len(batch):
                raise ValueError(f"批次行数不匹配 {len(translated)}/{len(batch)}")

            for item, trans in zip(batch, translated, strict=True):
                item.content = f"{trans}\n{item.content}"
            self._stats["batch_success"] += len(batch)
            return batch
        except ValueError as err:
            logger.warning(f"批次译文行数不匹配（{err}），降级为逐条翻译")
            self._stats["batch_fail"] += 1
            return [
                self.__process_single(all_subs, start_idx + offset, item, stop_event=stop_event, translator=translator)
                for offset, item in enumerate(batch)
            ]

    def __process_single(
        self,
        all_subs: list[srt.Subtitle],
        idx: int,
        item: srt.Subtitle,
        stop_event: Event | None = None,
        translator: OpenAi | None = None,
    ) -> srt.Subtitle:
        flattened = self._flatten_text(item.content)
        if not flattened:
            return item
        context = self.__get_context(all_subs, [idx], is_batch=False) if self._context_window > 0 else None
        success, trans = self.__translate_to_zh(
            flattened,
            context,
            stop_event=stop_event,
            translator=translator,
        )
        if success:
            item.content = f"{trans}\n{item.content}"
            self._stats["line_fallback"] += 1
        else:
            raise RuntimeError(f"字幕翻译失败：{trans}")
        return item

    def __translate_zh_subtitle(
        self,
        source_lang: str,
        source_subtitle: str,
        dest_subtitle: str,
        stop_event: Event | None = None,
        translator: OpenAi | None = None,
    ):
        self._stats = {"total": 0, "batch_success": 0, "batch_fail": 0, "line_fallback": 0}
        subs = self.__load_srt(source_subtitle)
        if source_lang in ENGLISH_LANG_TAGS and self._enable_merge:
            valid_subs = self.__merge_srt(subs)
            logger.info(f"英文字幕合并完成：{len(subs)} -> {len(valid_subs)} 条")
        else:
            valid_subs = subs

        if not valid_subs:
            raise ValueError("源字幕为空，不生成或投放字幕")

        self._stats["total"] = len(valid_subs)
        processed: list[srt.Subtitle] = []
        batch_size = max(1, self._batch_size)

        for start_idx in range(0, len(valid_subs), batch_size):
            batch = valid_subs[start_idx:start_idx + batch_size]
            processed.extend(
                self.__process_items(
                    valid_subs,
                    start_idx,
                    batch,
                    stop_event=stop_event,
                    translator=translator,
                )
            )
            logger.info(f"翻译进度：{len(processed)}/{len(valid_subs)}")

        self.__save_srt(dest_subtitle, processed)
        success_rate = self._stats["batch_success"] / self._stats["total"] * 100
        logger.info(
            f"翻译统计：共 {self._stats['total']} 条，批次成功 {self._stats['batch_success']} 条 ({success_rate:.1f}%)，"
            f"批次降级 {self._stats['batch_fail']} 次，单条翻译 {self._stats['line_fallback']} 条"
        )

    def __subtitle_files(self, video_file: str) -> tuple[str, ...]:
        video = Path(video_file)
        prefix = f"{video.stem}."
        candidates = []
        with os.scandir(video.parent) as entries:
            for entry in entries:
                if not entry.name.startswith(prefix) or Path(entry.name).suffix.lower() not in ALL_SUBTITLE_EXTENSIONS:
                    continue
                if entry.is_file() and Path(entry.path).resolve().is_relative_to(self._source_directory.resolve()):
                    candidates.append(entry.name)
        return tuple(sorted(candidates))

    @staticmethod
    def __external_subtitle_exists(
        video_file: str,
        subtitle_files: tuple[str, ...],
        prefer_langs=None,
        only_srt: bool = False,
        strict: bool = True,
    ) -> tuple[bool, str | None, str | None]:
        """查找源视频同目录下的外挂字幕，仅依据文件名语言标记匹配。"""
        video_dir, video_basename = os.path.split(video_file)
        video_stem, _ = os.path.splitext(video_basename)

        if isinstance(prefer_langs, str) and prefer_langs:
            normalized_prefers = {_normalize_lang_code(prefer_langs) or prefer_langs.lower()}
        elif prefer_langs:
            normalized_prefers = {_normalize_lang_code(lang) or str(lang).lower() for lang in prefer_langs}
        else:
            normalized_prefers = None

        subtitle_extensions = {".srt"} if only_srt else ALL_SUBTITLE_EXTENSIONS

        def parse_lang(props: str) -> str | None:
            if not props:
                return None
            parts = props.split(".")
            for part in reversed(parts):
                if part.lower() in METADATA_FLAGS:
                    continue
                code = _normalize_lang_code(part)
                if code:
                    return code
            return None

        fallback_lang = None
        fallback_file = None
        prefix = f"{video_stem}."

        for filename in subtitle_files:
            if not filename.startswith(prefix):
                continue
            _, ext = os.path.splitext(filename)
            if ext.lower() not in subtitle_extensions:
                continue

            props_str = filename[len(prefix):-len(ext)]
            subtitle_lang = parse_lang(props_str)
            if not subtitle_lang:
                continue

            if normalized_prefers:
                if subtitle_lang in normalized_prefers:
                    return True, subtitle_lang, filename
                if fallback_lang is None:
                    fallback_lang = subtitle_lang
                    fallback_file = filename
            else:
                return True, subtitle_lang, filename

        if not strict and fallback_lang:
            return True, fallback_lang, fallback_file
        return False, None, None

    def get_form(self) -> tuple[list[dict], dict[str, Any]]:
        """拼装插件配置页面与默认配置。"""
        return [
            {
                "component": "VForm",
                "content": [
                    {
                        "component": "VRow",
                        "content": [
                            {
                                "component": "VCol",
                                "props": {"cols": 12, "md": 4},
                                "content": [
                                    {
                                        "component": "VSwitch",
                                        "props": {
                                            "model": "enabled",
                                            "label": "启用插件",
                                            "color": "primary",
                                        },
                                    }
                                ],
                            },
                            {
                                "component": "VCol",
                                "props": {"cols": 12, "md": 4},
                                "content": [
                                    {
                                        "component": "VSwitch",
                                        "props": {
                                            "model": "clear_history",
                                            "label": "清理历史记录",
                                        },
                                    }
                                ],
                            },
                            {
                                "component": "VCol",
                                "props": {"cols": 12, "md": 4},
                                "content": [
                                    {
                                        "component": "VSwitch",
                                        "props": {
                                            "model": "send_notify",
                                            "label": "发送通知",
                                        },
                                    }
                                ],
                            },
                        ],
                    },
                    {
                        "component": "VRow",
                        "content": [
                            {
                                "component": "VCol",
                                "props": {"cols": 12, "md": 6},
                                "content": [
                                    {
                                        "component": "VSwitch",
                                        "props": {
                                            "model": "listen_transfer_event",
                                            "label": "媒体入库自动执行",
                                            "hint": "copy 入库成功后读取源目录字幕，仅将译后字幕写入媒体库",
                                        },
                                    }
                                ],
                            },
                            {
                                "component": "VCol",
                                "props": {"cols": 12, "md": 6},
                                "content": [
                                    {
                                        "component": "VSwitch",
                                        "props": {
                                            "model": "run_now",
                                            "label": "手动执行一次",
                                            "color": "secondary",
                                        },
                                    }
                                ],
                            },
                        ],
                    },
                    {
                        "component": "VRow",
                        "content": [
                            {
                                "component": "VCol",
                                "props": {"cols": 12},
                                "content": [
                                    {
                                        "component": "VTextField",
                                        "props": {
                                            "model": "source_directory",
                                            "label": "源视频目录",
                                            "hint": "容器内绝对路径；自动与手动任务均仅从此目录读取视频与字幕",
                                        },
                                    }
                                ],
                            }
                        ],
                    },
                    {
                        "component": "VRow",
                        "props": {"v-show": "run_now"},
                        "content": [
                            {
                                "component": "VCol",
                                "props": {"cols": 12},
                                "content": [
                                    {
                                        "component": "VTextarea",
                                        "props": {
                                            "model": "path_list",
                                            "label": "手动处理路径",
                                            "rows": 3,
                                            "placeholder": "源视频目录内的视频文件或文件夹绝对路径，每行一个；需已有 copy 整理成功记录",
                                        },
                                    }
                                ],
                            }
                        ],
                    },
                    {
                        "component": "VRow",
                        "content": [
                            {
                                "component": "VCol",
                                "props": {"cols": 12, "md": 4},
                                "content": [
                                    {
                                        "component": "VTextField",
                                        "props": {
                                            "model": "file_size",
                                            "label": "最小视频体积(MB)",
                                            "placeholder": "默认 10",
                                        },
                                    }
                                ],
                            },
                            {
                                "component": "VCol",
                                "props": {"cols": 12, "md": 4},
                                "content": [
                                    {
                                        "component": "VSelect",
                                        "props": {
                                            "model": "translate_preference",
                                            "label": "源字幕语言偏好",
                                            "hint": "存在多语言字幕时优先选用哪种语言作为翻译来源",
                                            "items": [
                                                {"title": "仅英文", "value": "english_only"},
                                                {"title": "英文优先", "value": "english_first"},
                                                {"title": "原音优先", "value": "origin_first"},
                                            ],
                                        },
                                    }
                                ],
                            },
                            {
                                "component": "VCol",
                                "props": {"cols": 12, "md": 4},
                                "content": [
                                    {
                                        "component": "VSwitch",
                                        "props": {
                                            "model": "translate_zh",
                                            "label": "翻译成中文",
                                            "hint": "开启后输出中文在上、原文在下的双语 SRT",
                                        },
                                    }
                                ],
                            },
                        ],
                    },
                    {
                        "component": "VExpansionPanels",
                        "props": {"variant": "accordion", "multiple": True},
                        "content": [
                            {
                                "component": "VExpansionPanel",
                                "props": {"v-show": "translate_zh"},
                                "content": [
                                    {
                                        "component": "VExpansionPanelTitle",
                                        "text": "大模型接口设置",
                                    },
                                    {
                                        "component": "VExpansionPanelText",
                                        "content": [
                                            {
                                                "component": "VRow",
                                                "content": [
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VSwitch",
                                                                "props": {
                                                                    "model": "use_chatgpt",
                                                                    "label": "复用 ChatGPT 插件配置",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VSwitch",
                                                                "props": {
                                                                    "model": "openai_proxy",
                                                                    "label": "使用代理服务器",
                                                                    "v-show": "!use_chatgpt",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VSwitch",
                                                                "props": {
                                                                    "model": "compatible",
                                                                    "label": "兼容模式",
                                                                    "v-show": "!use_chatgpt",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                ],
                                            },
                                            {
                                                "component": "VRow",
                                                "content": [
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VTextField",
                                                                "props": {
                                                                    "model": "openai_url",
                                                                    "label": "API 地址",
                                                                    "placeholder": "https://api.openai.com",
                                                                    "v-show": "!use_chatgpt",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VTextField",
                                                                "props": {
                                                                    "model": "openai_key",
                                                                    "label": "API 密钥",
                                                                    "placeholder": "sk-xxx",
                                                                    "v-show": "!use_chatgpt",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VTextField",
                                                                "props": {
                                                                    "model": "openai_model",
                                                                    "label": "模型名称",
                                                                    "placeholder": "gpt-3.5-turbo",
                                                                    "v-show": "!use_chatgpt",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                ],
                                            },
                                        ],
                                    },
                                ],
                            },
                            {
                                "component": "VExpansionPanel",
                                "props": {"v-show": "translate_zh"},
                                "content": [
                                    {
                                        "component": "VExpansionPanelTitle",
                                        "text": "翻译参数设置",
                                    },
                                    {
                                        "component": "VExpansionPanelText",
                                        "content": [
                                            {
                                                "component": "VRow",
                                                "content": [
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VTextField",
                                                                "props": {
                                                                    "model": "context_window",
                                                                    "label": "上下文窗口大小",
                                                                    "placeholder": "5",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VTextField",
                                                                "props": {
                                                                    "model": "max_retries",
                                                                    "label": "请求重试次数",
                                                                    "placeholder": "3",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VSwitch",
                                                                "props": {
                                                                    "model": "enable_merge",
                                                                    "label": "翻译英文时合并整句",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                ],
                                            },
                                            {
                                                "component": "VRow",
                                                "content": [
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4},
                                                        "content": [
                                                            {
                                                                "component": "VSwitch",
                                                                "props": {
                                                                    "model": "enable_batch",
                                                                    "label": "启用批量翻译",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "component": "VCol",
                                                        "props": {"cols": 12, "md": 4, "v-show": "enable_batch"},
                                                        "content": [
                                                            {
                                                                "component": "VTextField",
                                                                "props": {
                                                                    "model": "batch_size",
                                                                    "label": "每批翻译行数",
                                                                    "placeholder": "10",
                                                                },
                                                            }
                                                        ],
                                                    },
                                                ],
                                            },
                                        ],
                                    },
                                ],
                            },
                        ],
                    },
                    {
                        "component": "VRow",
                        "content": [
                            {
                                "component": "VCol",
                                "props": {"cols": 12},
                                "content": [
                                    {
                                        "component": "VAlert",
                                        "props": {
                                            "type": "success",
                                            "variant": "tonal",
                                        },
                                        "content": [
                                            {
                                                "component": "span",
                                                "text": "详细说明参考：",
                                            },
                                            {
                                                "component": "a",
                                                "props": {
                                                    "href": "https://github.com/ljnpng/MoviePilot-Plugins/blob/main/plugins.v2/ssdsubtitletranslate/README.md",
                                                    "target": "_blank",
                                                },
                                                "content": [
                                                    {
                                                        "component": "u",
                                                        "text": "README",
                                                    }
                                                ],
                                            },
                                        ],
                                    }
                                ],
                            }
                        ],
                    },
                ],
            }
        ], {
            "enabled": False,
            "clear_history": False,
            "send_notify": False,
            "listen_transfer_event": True,
            "source_directory": "/downloads",
            "run_now": False,
            "path_list": "",
            "file_size": "10",
            "translate_preference": "english_first",
            "translate_zh": False,
            "use_chatgpt": True,
            "openai_proxy": False,
            "compatible": False,
            "openai_url": "https://api.openai.com",
            "openai_key": None,
            "openai_model": "gpt-3.5-turbo",
            "context_window": 5,
            "max_retries": 3,
            "enable_merge": False,
            "enable_batch": True,
            "batch_size": 10,
        }

    def get_api(self) -> list[dict[str, Any]]:
        return []

    def get_page(self) -> list[dict]:
        tasks: dict[str, TaskItem] = self.load_tasks()
        sorted_tasks = sorted(tasks.items(), key=lambda x: x[1].add_time, reverse=True)

        status_classes = {
            TaskStatus.PENDING: "text-info",
            TaskStatus.IN_PROGRESS: "text-warning",
            TaskStatus.COMPLETED: "text-success",
            TaskStatus.IGNORED: "text-muted",
            TaskStatus.FAILED: "text-error",
        }
        source_labels = {
            TaskSource.MANUAL: "手动添加",
            TaskSource.EVENT: "入库触发",
        }
        status_labels = {
            TaskStatus.PENDING: "等待中",
            TaskStatus.IN_PROGRESS: "处理中",
            TaskStatus.COMPLETED: "已完成",
            TaskStatus.IGNORED: "已忽略",
            TaskStatus.FAILED: "失败",
        }

        rows = []
        for _, task in sorted_tasks:
            rows.append({
                "component": "tr",
                "props": {"class": "text-sm"},
                "content": [
                    {"component": "td", "text": task.add_time.strftime("%Y-%m-%d %H:%M:%S")},
                    {"component": "td", "text": task.video_file},
                    {"component": "td", "text": task.target_video or "-"},
                    {"component": "td", "text": source_labels.get(task.source, str(task.source))},
                    {
                        "component": "td",
                        "text": task.complete_time.strftime("%Y-%m-%d %H:%M:%S") if task.complete_time else "-",
                    },
                    {
                        "component": "td",
                        "props": {"class": status_classes.get(task.status, "")},
                        "text": status_labels.get(task.status, str(task.status)),
                    },
                ],
            })

        return [
            {
                "component": "VRow",
                "content": [
                    {
                        "component": "VCol",
                        "props": {"cols": 12},
                        "content": [
                            {
                                "component": "VTable",
                                "props": {"hover": True},
                                "content": [
                                    {
                                        "component": "thead",
                                        "content": [
                                            {"component": "th", "props": {"class": "text-start ps-4"}, "text": "添加时间"},
                                            {"component": "th", "props": {"class": "text-start ps-4"}, "text": "源视频"},
                                            {"component": "th", "props": {"class": "text-start ps-4"}, "text": "媒体库视频"},
                                            {"component": "th", "props": {"class": "text-start ps-4"}, "text": "来源"},
                                            {"component": "th", "props": {"class": "text-start ps-4"}, "text": "完成时间"},
                                            {"component": "th", "props": {"class": "text-start ps-4"}, "text": "状态"},
                                        ],
                                    },
                                    {"component": "tbody", "content": rows},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]

    @staticmethod
    def get_command() -> list[dict[str, Any]]:
        return []

    def get_state(self) -> bool:
        return self._running

    def stop_service(self):
        with self._tasks_lock:
            old_event = self._event
            old_thread = self._consumer_thread
            old_queue = self._task_queue
            old_translator = self._openai

            self._running = False
            self._consumer_thread = None
            self._task_queue = None
            self._current_processing_task = None
            self._openai = None
            self._event = Event()
            self._pending_tasks.clear()
            old_event.set()

            if self._tasks is not None:
                for task in self._tasks.values():
                    if task.status in (TaskStatus.PENDING, TaskStatus.IN_PROGRESS):
                        task.status = TaskStatus.FAILED
                        task.complete_time = datetime.now()
                self.save_tasks()

        if old_queue is not None:
            while True:
                try:
                    old_queue.get_nowait()
                    old_queue.task_done()
                except queue.Empty:
                    break
            logger.info("任务队列已清空")

        if old_thread and old_thread.is_alive():
            logger.info("正在停止双语译幕任务...")
            old_thread.join(timeout=self._stop_timeout)
            if old_thread.is_alive():
                logger.warning("旧任务线程仍在等待外部请求返回，已脱离当前服务并将自行退出")
        elif old_thread is None and old_translator is not None:
            old_translator.close()

        logger.info("双语译幕服务已停止")
