import random
import time
from http import HTTPStatus
from threading import Event

import httpx
import openai

from app.log import logger


SYSTEM_PROMPT = """您是一位专业影视字幕翻译专家，请严格遵循以下规则：
1. 将原文精准翻译为简体中文，忠实原意。
2. 使用自然口语化表达，符合中文观影习惯。
3. 结合上下文语境，保持人物称谓、专有名词与语气连贯。
4. 逐行翻译待译内容：输入有几行就严格输出对应的几行，不要合并、拆分或遗漏行，不要输出上下文。
5. 仅输出译文，不要附加序号、开场白、解释说明或总结。"""

DEFAULT_REQUEST_TIMEOUT = 60.0
RETRYABLE_STATUS_CODES = frozenset({HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.CONFLICT, HTTPStatus.TOO_MANY_REQUESTS})


class OpenAi:
    def __init__(
        self,
        api_key: str,
        api_url: str = "https://api.openai.com",
        proxy: dict[str, str] | None = None,
        model: str = "gpt-3.5-turbo",
        compatible: bool = False,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ):
        base_url = api_url.strip().rstrip("/")
        if not compatible:
            base_url += "/v1"
        self._model = model
        proxy_url = proxy.get("https") or proxy.get("http") if proxy else None
        http_client = httpx.Client(proxy=proxy_url, timeout=timeout) if proxy_url else None
        try:
            self.client = openai.OpenAI(
                api_key=api_key, base_url=base_url, http_client=http_client,
                timeout=timeout, max_retries=0,
            )
        except Exception:
            if http_client is not None:
                http_client.close()
            raise

    def close(self):
        try:
            self.client.close()
        except Exception as error:
            logger.debug(f"关闭翻译客户端失败：{type(error).__name__}")

    def translate_to_zh(
        self,
        text: str,
        context: str | None = None,
        max_retries: int = 3,
        stop_event: Event | None = None,
    ) -> tuple[bool, str]:
        user_prompt = f"翻译上下文：\n{context}\n\n需要翻译的内容：\n{text}" if context else f"请翻译：\n{text}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        retries = max(0, max_retries)
        for attempt in range(retries + 1):
            if stop_event is not None and stop_event.is_set():
                return False, "任务已中断"
            try:
                completion = self.client.chat.completions.create(
                    model=self._model, user="MoviePilot", messages=messages,
                    temperature=0.2, top_p=0.9,
                )
                content = completion.choices[0].message.content if completion.choices else None
                result = (content or "").strip()
                if not result:
                    return False, "模型返回空译文"
                return True, result
            except openai.APIStatusError as error:
                last_error = f"翻译接口返回 HTTP {error.status_code}"
                retryable = error.status_code in RETRYABLE_STATUS_CODES or error.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR
            except openai.APIConnectionError as error:
                last_error = f"翻译接口连接失败：{type(error).__name__}"
                retryable = True
            except Exception as error:
                last_error = f"处理模型响应失败：{type(error).__name__}"
                retryable = False

            if not retryable or attempt == retries:
                logger.error(last_error)
                return False, last_error
            delay = 2 ** attempt + random.uniform(0.1, 0.9)
            logger.warning(f"{last_error}，{delay:.1f} 秒后重试 ({attempt + 1}/{retries})")
            if stop_event is None:
                time.sleep(delay)
            elif stop_event.wait(delay):
                return False, "任务已中断"
        return False, "翻译请求未完成"
