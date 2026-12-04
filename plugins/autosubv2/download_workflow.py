"""下载源文件处理与媒体库字幕投放，状态独立于单次翻译线程持久化。"""

from __future__ import annotations

import copy
import os
import shutil
import tempfile
from pathlib import Path
from threading import RLock


class DownloadWorkflow:
    def __init__(self, state, save, enqueue, history_lookup, download_roots, media_roots, extensions, file_lookup):
        self.state = copy.deepcopy(state or {"initialized": False, "torrents": {}, "jobs": {}})
        self.save = save
        self.enqueue = enqueue
        self.history_lookup = history_lookup
        self.file_lookup = file_lookup
        self.download_roots = [Path(path).resolve() for path in download_roots if str(path).strip()]
        self.media_roots = [Path(path).resolve() for path in media_roots if str(path).strip()]
        self.extensions = {extension.lower() for extension in extensions}
        self.lock = RLock()
        # 上次进程中排队或执行的任务重新入队，已生成的字幕只重试投放。
        for job in self.state["jobs"].values():
            if job["status"] == "queued":
                job["status"] = "pending"

    @staticmethod
    def _inside(path, roots):
        return any(path.is_relative_to(root) and path != root for root in roots)

    @staticmethod
    def _file_field(item, name, default=None):
        return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)

    def _persist(self):
        self.save(copy.deepcopy(self.state))

    def poll(self, torrents):
        if torrents is None:
            return
        with self.lock:
            baseline = not self.state["initialized"]
            for torrent in torrents:
                key = f"{torrent.downloader}:{torrent.hash}"
                progress = float(torrent.progress or 0)
                previous = self.state["torrents"].get(key)
                # 首次启用不处理已经完成的存量种子，避免批量翻译整个做种库。
                if baseline and previous is None and progress >= 100:
                    self.state["torrents"][key] = "ignored"
                    continue
                if previous in ("submitted", "ignored"):
                    continue
                self.state["torrents"][key] = "watching"
                if progress < 100:
                    continue
                content_path = Path(torrent.content_path or torrent.path).resolve()
                if not self._inside(content_path, self.download_roots):
                    continue
                if not content_path.exists():
                    continue
                videos = self._torrent_videos(torrent, content_path)
                if videos is None:
                    continue
                found_video = False
                for video in videos:
                    if video.suffix.lower() not in self.extensions:
                        continue
                    if not self._inside(video.resolve(), self.download_roots):
                        continue
                    self._register(video, torrent.downloader, torrent.hash)
                    found_video = True
                if found_video:
                    self.state["torrents"][key] = "submitted"
            self.state["initialized"] = True
            self._persist()
            self._enqueue_pending()
        self.reconcile()

    def _torrent_videos(self, torrent, content_path):
        files = self.file_lookup(torrent.hash, torrent.downloader)
        if files is None:
            return None
        if not isinstance(files, list):
            files = files.data
        save_path = Path(torrent.save_path).resolve() if torrent.save_path else content_path.parent
        videos = []
        for item in files:
            if self._file_field(item, "priority", 1) == 0 or self._file_field(item, "progress", 1) < 1:
                continue
            name = self._file_field(item, "name")
            if not name:
                continue
            video = (save_path / name).resolve()
            if video != content_path and not video.is_relative_to(content_path):
                continue
            if video.suffix.lower() in self.extensions and not video.is_file():
                return None
            videos.append(video)
        return videos

    def resume(self):
        with self.lock:
            self._enqueue_pending()
        self.reconcile()

    def register_manual(self, video):
        with self.lock:
            video = Path(video).resolve()
            if not self._inside(video, self.download_roots) or not video.is_file():
                raise ValueError(f"媒体路径不在下载目录内或不存在：{video}")
            self._register(video, None, None, retry=True, manual=True)
            self._persist()
            self._enqueue_pending()

    def _register(self, video, downloader, download_hash, retry=False, manual=False):
        source = str(video)
        existing = self.state["jobs"].get(source)
        if existing and not (retry and existing["status"] in ("failed", "skipped")):
            return
        self.state["jobs"][source] = {
            "downloader": downloader,
            "download_hash": download_hash,
            "manual": manual,
            "status": "pending",
            "outputs": [],
            "destinations": [],
            "error": "",
        }

    def _enqueue_pending(self):
        for source, job in self.state["jobs"].items():
            if job["status"] != "pending":
                continue
            job["status"] = "queued"
            self._persist()
            try:
                self.enqueue(source, job.get("manual", False))
            except Exception as error:
                job["status"] = "pending"
                job["error"] = str(error)
                self._persist()

    def generated(self, source, outputs):
        with self.lock:
            job = self.state["jobs"][source]
            job.update(status="generated", outputs=[str(path) for path in outputs], error="")
            self._persist()
        self.reconcile()

    def finished(self, source, status):
        with self.lock:
            job = self.state["jobs"].get(source)
            if not job or job["status"] not in ("queued", "pending"):
                return
            job["status"] = "skipped" if status == "ignored" else "failed"
            job["error"] = "已有目标字幕或文件小于大小限制" if status == "ignored" else "字幕生成失败，查看插件日志"
            self._persist()

    def reconcile(self):
        with self.lock:
            for source, job in self.state["jobs"].items():
                if job["status"] != "generated":
                    continue
                try:
                    history = self.history_lookup(source)
                    if not history or not history.status or not history.dest:
                        job["error"] = "等待视频整理成功"
                        continue
                    if history.src_storage != "local" or history.dest_storage != "local":
                        raise ValueError("仅支持本地下载目录和本地媒体库")
                    if history.mode != "copy":
                        raise ValueError("仅向使用 copy 整理的视频投放字幕")
                    if job["download_hash"] and history.download_hash != job["download_hash"]:
                        raise ValueError("整理记录的下载任务不匹配")
                    if job["downloader"] and history.downloader != job["downloader"]:
                        raise ValueError("整理记录的下载器不匹配")
                    target_video = Path(history.dest).resolve()
                    if not self._inside(target_video, self.media_roots):
                        raise ValueError("整理目标不在配置的媒体库目录内")
                    if not target_video.is_file():
                        job["error"] = "等待媒体库视频可访问"
                        continue
                    destinations = []
                    for output in job["outputs"]:
                        output = Path(output)
                        source_video = Path(source)
                        if (output.parent.resolve() != source_video.parent.resolve()
                                or not output.name.startswith(source_video.stem + ".")
                                or output.suffix.lower() != ".srt"):
                            raise ValueError("生成字幕路径不属于源视频")
                        suffix = output.name[len(source_video.stem):]
                        destination = target_video.with_name(target_video.stem + suffix)
                        self._copy_subtitle(output, destination)
                        destinations.append(str(destination))
                    job.update(status="delivered", destinations=destinations, error="")
                except Exception as error:
                    # 保留生成结果，后续检查继续投放，不重复调用翻译接口。
                    job["error"] = str(error)
            self._persist()

    @staticmethod
    def _copy_subtitle(source, destination):
        if destination.exists():
            if source.read_bytes() != destination.read_bytes():
                raise FileExistsError(f"目标字幕已存在且内容不同：{destination}")
            return
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".autosub-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                with source.open("rb") as original:
                    shutil.copyfileobj(original, stream)
                stream.flush()
                os.fsync(stream.fileno())
            # 同目录硬链接发布完整文件，目标已存在时不会覆盖。
            try:
                os.link(temporary, destination)
            except FileExistsError:
                if source.read_bytes() != destination.read_bytes():
                    raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
