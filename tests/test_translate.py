"""翻译模块单元测试：不联网，全部通过替换 ``_request`` 实现。

覆盖四个曾经真实出问题的点：
1. 翻译失败不写缓存（否则修正密钥后同一文本仍然返回原文）；
2. 空片段不进入批量请求（否则百度返回行数不足，整批退回逐条）；
3. 返回行数与入参不一致时逐条回退，且顺序不串；
4. 命中缓存后不再发请求。
"""

from __future__ import annotations

from app.services.translate import BaiduTranslator


def _make(monkeypatch, replies: list[list[str] | None]):
    """构造启用了翻译的实例，并把 _request 换成按顺序返回预设值的假函数。"""
    translator = BaiduTranslator("app-id", "app-key", retries=0)
    calls: list[str] = []
    queue = list(replies)

    def fake_request(text: str, source_lang: str, target_lang: str) -> list[str] | None:
        calls.append(text)
        return queue.pop(0) if queue else None

    monkeypatch.setattr(translator, "_request", fake_request)
    return translator, calls


def test_failure_is_not_cached(monkeypatch):
    translator, calls = _make(monkeypatch, [None, ["你好"]])

    assert translator.translate("hello", "en", "zh") == "hello"
    # 第一次失败不应写缓存，第二次必须重新请求并成功
    assert translator.translate("hello", "en", "zh") == "你好"
    assert len(calls) == 2


def test_blank_segments_are_kept_but_not_sent(monkeypatch):
    translator, calls = _make(monkeypatch, [["甲", "丙"]])

    result = translator.translate_lines(["a", "", "c"], "en", "zh")

    assert result == ["甲", "", "丙"]      # 长度与入参一致，顺序不乱
    assert calls == ["a\nc"]              # 空串没有进入请求体


def test_line_count_mismatch_falls_back_to_single(monkeypatch):
    translator, calls = _make(monkeypatch, [["只有一行"], ["甲"], ["乙"]])

    result = translator.translate_lines(["a", "b"], "en", "zh")

    assert result == ["甲", "乙"]
    assert calls == ["a\nb", "a", "b"]    # 1 次批量 + 2 次逐条


def test_cache_hit_skips_second_request(monkeypatch):
    translator, calls = _make(monkeypatch, [["你好"]])

    assert translator.translate_lines(["a"], "en", "zh") == ["你好"]
    assert translator.translate_lines(["a"], "en", "zh") == ["你好"]

    assert len(calls) == 1


def test_long_lines_are_split_by_bytes(monkeypatch):
    translator, calls = _make(monkeypatch, [["甲"], ["乙"]])

    # 每条 800 个汉字 ≈ 2400 字节，超过单次 1500 字节上限，必须拆成两次请求
    result = translator.translate_lines(["长" * 800, "句" * 800], "zh", "en")

    assert result == ["甲", "乙"]
    assert len(calls) == 2


def test_disabled_translator_returns_input():
    translator = BaiduTranslator("", "")

    assert translator.enabled is False
    assert translator.translate_lines(["a", "b"], "en", "zh") == ["a", "b"]
