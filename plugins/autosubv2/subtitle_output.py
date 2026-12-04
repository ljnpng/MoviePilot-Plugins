"""仅投放生成的 SRT；不读取媒体库视频内容。"""

import os
import shutil
import tempfile
from pathlib import Path


SUBTITLE_FILE_MODE = 0o644


def publish_subtitle(subtitle_file, source_video, target_video):
    subtitle = Path(subtitle_file)
    source = Path(source_video)
    target = Path(target_video)
    if (subtitle.parent.resolve() != source.parent.resolve()
            or not subtitle.name.startswith(source.stem + ".")
            or subtitle.suffix.lower() != ".srt"):
        raise ValueError("字幕文件不属于下载源视频")
    suffix = subtitle.name[len(source.stem):]
    destination = target.with_name(target.stem + suffix)
    if destination.exists():
        if subtitle.read_bytes() != destination.read_bytes():
            raise FileExistsError(f"目标字幕已存在且内容不同：{destination}")
        return destination

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".autosub-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            with subtitle.open("rb") as original:
                shutil.copyfileobj(original, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), SUBTITLE_FILE_MODE)
        # 同目录硬链接发布完整字幕，不覆盖并发写入的文件。
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if subtitle.read_bytes() != destination.read_bytes():
                raise
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
