"""字幕翻译（百度翻译开放平台）。

设计要点：
1. 未配置密钥时 ``enabled`` 为 False，调用方直接返回原文，功能不报错；
2. 逐条调用会出现"一个视频几百次请求"的问题，这里按行批量提交
   （百度接口支持多行文本，返回同样多行的结果）；切块同时受行数与字节数
   限制，返回行数对不上时自动回落到逐条翻译；
3. 只缓存成功的译文：失败时返回原文但不写缓存，修正密钥后无需重启即可生效；
4. 遇到 54003（访问频率受限）等可重试错误时退避重试，并用 Session 复用连接。
"""

from __future__ import annotations

import hashlib
import logging
import random
import threading
import time
from collections import OrderedDict

import requests

from app.config import LANG_MAP

logger = logging.getLogger(__name__)

ENDPOINT = "https://fanyi-api.baidu.com/api/trans/vip/translate"
MAX_LINES_PER_REQUEST = 20
MAX_BYTES_PER_REQUEST = 1500      # 百度单次 q 上限 6000 字节，留出 URL 编码余量
RETRY_CODES = {"54003", "52001"}  # 频率受限 / 请求超时，值得重试
CACHE_MAX_ENTRIES = 5000


class BaiduTranslator:
    """百度通用翻译 API 的轻量封装。"""

    def __init__(
        self,
        app_id: str,
        app_key: str,
        timeout: float = 10.0,
        retries: int = 1,
        cache_size: int = CACHE_MAX_ENTRIES,
    ) -> None:
        self.app_id = app_id
        self.app_key = app_key
        self.timeout = timeout
        self.retries = max(0, retries)
        self.cache_size = max(0, cache_size)
        self.verified = False          # 是否成功跑通过一次真实翻译
        self.last_error: str | None = None
        self._cache: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._lock = threading.Lock()  # 同时保护 Session 与缓存
        self._session = requests.Session()

    @property
    def enabled(self) -> bool:
        return bool(self.app_id and self.app_key)

    # ------------------------------------------------------------------ 缓存
    def _cache_get(self, text: str, source_lang: str, target_lang: str) -> str | None:
        with self._lock:
            return self._cache.get((text, source_lang, target_lang))

    def _cache_put(self, text: str, translated: str, source_lang: str, target_lang: str) -> None:
        if self.cache_size <= 0:
            return
        key = (text, source_lang, target_lang)
        with self._lock:
            self._cache[key] = translated
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    # ------------------------------------------------------------------ 内部
    def _sign(self, text: str, salt: int, target_lang: str) -> dict[str, str | int]:
        sign = hashlib.md5(
            f"{self.app_id}{text}{salt}{self.app_key}".encode("utf-8")
        ).hexdigest()
        return {
            "q": text,
            "from": "auto",
            "to": target_lang,
            "appid": self.app_id,
            "salt": salt,
            "sign": sign,
        }

    def _request(self, text: str, source_lang: str, target_lang: str) -> list[str] | None:
        params = self._sign(text, random.randint(32768, 65536), LANG_MAP.get(target_lang, target_lang))
        params["from"] = LANG_MAP.get(source_lang, "auto")

        for attempt in range(self.retries + 1):
            try:
                with self._lock:                    # Session 非线程安全
                    response = self._session.get(ENDPOINT, params=params, timeout=self.timeout)
                payload = response.json()
            except (requests.RequestException, ValueError) as exc:
                message = f"{type(exc).__name__}: {exc}"
                if attempt < self.retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                self._record_error(message)
                return None

            error_code = str(payload.get("error_code") or "")
            if not error_code:                      # 成功
                self.verified = True
                self.last_error = None
                results = payload.get("trans_result") or []
                return [item.get("dst") or item.get("src", "") for item in results]

            message = f"{error_code} {payload.get('error_msg', '')}".strip()
            if error_code in RETRY_CODES and attempt < self.retries:
                time.sleep(0.6 * (attempt + 1))
                continue
            self._record_error(message)
            return None

        return None

    def _record_error(self, message: str) -> None:
        """同一错误只打一次日志，避免批量翻译时刷屏。"""
        if message != self.last_error:
            logger.warning("百度翻译失败：%s", message)
        self.last_error = message

    # ------------------------------------------------------------------ 对外
    def translate(self, text: str, source_lang: str = "auto", target_lang: str = "zh") -> str:
        """翻译单条文本；任何失败都回退为原文，保证转写主流程不中断。"""
        if not self.enabled or not text.strip():
            return text

        cached = self._cache_get(text, source_lang, target_lang)
        if cached is not None:
            return cached

        lines = self._request(text, source_lang, target_lang)
        if not lines:                       # 失败：返回原文，且不写缓存
            return text

        result = lines[0]
        if result != text:                  # 译文与原文相同不占缓存
            self._cache_put(text, result, source_lang, target_lang)
        return result

    def translate_lines(
        self, texts: list[str], source_lang: str = "auto", target_lang: str = "zh"
    ) -> list[str]:
        """批量翻译多行文本，返回列表长度与入参严格一致（字幕对齐的前提）。"""
        output = list(texts)
        if not self.enabled or not texts:
            return output

        pending: list[int] = []
        for index, text in enumerate(texts):
            if not text.strip():            # 空片段不参与请求，原样保留
                continue
            cached = self._cache_get(text, source_lang, target_lang)
            if cached is not None:
                output[index] = cached
            else:
                pending.append(index)

        for group in self._chunk(pending, texts):
            fresh = self._request(
                "\n".join(texts[i] for i in group), source_lang, target_lang
            )
            if not fresh or len(fresh) != len(group):
                # 行数对不上：退回逐条翻译，保证不串行错位
                fresh = [self.translate(texts[i], source_lang, target_lang) for i in group]
            for index, translated in zip(group, fresh):
                output[index] = translated
                if translated != texts[index]:
                    self._cache_put(texts[index], translated, source_lang, target_lang)

        return output

    @staticmethod
    def _chunk(indices: list[int], texts: list[str]) -> list[list[int]]:
        """按「最多 20 行 且 累计不超过 1500 字节」切块。"""
        groups: list[list[int]] = []
        current: list[int] = []
        size = 0
        for index in indices:
            length = len(texts[index].encode("utf-8"))
            if current and (
                len(current) >= MAX_LINES_PER_REQUEST
                or size + length > MAX_BYTES_PER_REQUEST
            ):
                groups.append(current)
                current, size = [], 0
            current.append(index)
            size += length
        if current:
            groups.append(current)
        return groups
