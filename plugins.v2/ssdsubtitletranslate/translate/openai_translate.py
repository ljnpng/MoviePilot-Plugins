import random
import time
from threading import Event
from typing import Optional, Tuple

import openai

from app.log import logger


SYSTEM_PROMPT = """您是一位专业影视字幕翻译专家，请严格遵循以下规则：
1. 将原文精准翻译为简体中文，忠实原意。
2. 使用自然口语化表达，符合中文观影习惯。
3. 结合上下文语境，保持人物称谓、专有名词与语气连贯。
4. 逐行翻译待译内容：输入有几行就严格输出对应的几行，不要合并、拆分或遗漏行，不要输出上下文。
5. 仅输出译文，不要附加序号、开场白、解释说明或总结。"""

DEFAULT_REQUEST_TIMEOUT = 60.0


class OpenAi:
    _api_key: Optional[str] = None
    _api_url: Optional[str] = None
    _model: str = "gpt-3.5-turbo"

    def __init__(
        self,
        api_key: str = None,
        api_url: str = None,
        proxy: dict = None,
        model: str = None,
        compatible: bool = False,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ):
        self._api_key = api_key
        self._api_url = (api_url or "https://api.openai.com").strip()
        base_url = self._api_url if compatible else f"{self._api_url.rstrip('/')}/v1"

        proxy_url = None
        if isinstance(proxy, dict):
            proxy_url = proxy.get("https") or proxy.get("http")

        if proxy_url:
            import httpx
            http_client = httpx.Client(proxy=proxy_url, timeout=timeout)
            self.client = openai.OpenAI(
                api_key=self._api_key,
                base_url=base_url,
                http_client=http_client,
                timeout=timeout,
            )
        else:
            self.client = openai.OpenAI(
                api_key=self._api_key,
                base_url=base_url,
                timeout=timeout,
            )

        if model:
            self._model = model

    def close(self):
        """释放底层 HTTP 连接。"""
        if getattr(self, "client", None) is not None:
            try:
                self.client.close()
            except Exception as err:
                logger.debug(f"关闭翻译客户端失败：{err}")

    def translate_to_zh(
        self,
        text: str,
        context: str = None,
        max_retries: int = 3,
        stop_event: Optional[Event] = None,
    ) -> Tuple[bool, str]:
        """将待译字幕文本翻译为简体中文。"""
        user_prompt = (
            f"翻译上下文：\n{context}\n\n需要翻译的内容：\n{text}"
            if context
            else f"请翻译：\n{text}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        last_error = ""
        retries = max(0, int(max_retries))
        for attempt in range(retries + 1):
            if stop_event is not None and stop_event.is_set():
                return False, "任务已中断"
            try:
                completion = self.client.chat.completions.create(
                    model=self._model,
                    user="MoviePilot",
                    messages=messages,
                    temperature=0.2,
                    top_p=0.9,
                )
                content = completion.choices[0].message.content if completion.choices else None
                result = (content or "").strip()
                if not result:
                    raise ValueError("模型返回空译文")
                return True, result
            except Exception as err:
                last_error = str(err)
                if attempt < retries:
                    sleep_time = (2 ** attempt) + random.uniform(0.1, 0.9)
                    logger.warning(
                        f"翻译请求失败 (第 {attempt + 1} 次尝试)：{last_error}，{sleep_time:.1f} 秒后重试..."
                    )
                    if stop_event is not None:
                        if stop_event.wait(sleep_time):
                            return False, "任务已中断"
                    else:
                        time.sleep(sleep_time)
                else:
                    logger.error(f"翻译请求失败 (已重试 {retries} 次)：{last_error}")
                    return False, last_error
        return False, last_error
