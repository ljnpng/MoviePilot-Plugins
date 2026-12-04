import json
import subprocess

from app.log import logger


class Ffmpeg:

    @staticmethod
    def get_video_metadata(video_path):
        """获取视频元数据。"""
        if not video_path:
            return None

        command = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(video_path),
        ]
        try:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if result.returncode == 0:
                return json.loads(result.stdout.decode("utf-8"))
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            logger.warning(f"ffprobe 读取元数据失败 ({result.returncode})：{stderr or video_path}")
        except Exception as err:
            logger.error(f"ffprobe 执行异常：{err}")
        return None

    @staticmethod
    def extract_subtitle_from_video(video_path, subtitle_path, subtitle_index=None) -> bool:
        """从视频中提取文本字幕流为 SRT。"""
        if not video_path or not subtitle_path:
            return False

        command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-i", str(video_path)]
        if subtitle_index is not None:
            command.extend(["-map", f"0:s:{subtitle_index}"])
        command.append(str(subtitle_path))

        try:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if result.returncode == 0:
                return True
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            logger.warning(f"ffmpeg 提取内嵌字幕失败 ({result.returncode})：{stderr or video_path}")
        except Exception as err:
            logger.error(f"ffmpeg 提取内嵌字幕异常：{err}")
        return False
