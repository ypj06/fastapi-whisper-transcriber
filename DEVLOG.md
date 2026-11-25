# 开发日志

记录本项目的推进过程、遇到的问题与取舍，便于回溯。AI 工具使用情况见 [AI_USAGE.md](AI_USAGE.md)。

## 2026-06 课程期间：原型

- 在 `ypj06/whisper-fastapi` 中完成第一版：FastAPI 后端 + Streamlit 前端，推理用 faster-whisper。
- 同期单独写了 `local-audio-preprocessing-asr`：降噪、VAD、语音增强三组算法与评测脚本。

## 2026-11-11 重构（对齐作业方向 2）

把两个原型合成一个结构清晰、可交付的 FastAPI 服务，代码主要改动集中在一天内完成。

- 拆分：`backend_whisper.py`（700 余行单体）→ `app/api` + `app/services` + `app/preprocessing`。
- 修复原实现的四个实际问题：
  1. 生成 SRT、TXT、分段各调一次 `transcribe`，同一段音频推理 **3 遍** → 一次推理、由 segments 派生；
  2. `temp_{filename}` 作为临时路径，存在**路径穿越**风险 → 改用 `tempfile`；
  3. 硬编码作者本机路径 `D:\OneDrive\桌面\...`，换机器跑不通 → 改为环境变量；
  4. `preprocess_for_asr` 直接 `setattr` 到全局 `PRESETS`，**污染全局状态** → 改用 `dataclasses.replace`。
- 依赖瘦身：用 numpy 自实现 STFT/ISTFT，移除 librosa；音频读取改为 soundfile 优先、scipy 重采样。
- 补 pytest 用例，用假引擎替换真实推理，不需要下载模型即可运行。

## 2026-11-13 翻译链路排障

调试百度翻译字幕时遇到 `54001 Invalid Sign`，顺带发现几个真实缺陷：

- 翻译失败时把**原文写进了缓存**，导致改了密钥也不生效，必须重启进程；
- 空片段被拼进批量请求，百度返回行数少于入参，触发「整批退回逐条」，日志里 54001 刷屏；
- 未配置密钥却请求 `target_lang` 时静默输出原文，批量文件名却仍带 `_zh`，容易误判。

据此做了三处修改：失败不写缓存、批量前过滤空片段并按字节切块、未配密钥返回 400。

## 2026-11-25 收尾

- 补回被误删的 `translate()`，批量翻译逻辑改为「过滤空片段 + 按行/字节切块 + 行数不符逐条回退」。
- `/health` 增加 `translation_verified` 与 `translation_last_error`，不必翻后端日志就能看到
  `54001` 这类错误；前端侧边栏同步提示。
- 增加全局异常处理：500 不再只返回纯文本 `Internal Server Error`，而是带异常类型与信息，
  前端错误提示改为优先展示 `detail`。
- 批量接口的 `model_choice` 此前只声明未使用，现已按请求切换模型并在日志中说明。
- 接入 GitHub Actions：push 与 PR 时跑 `compileall` 与 `pytest`；测试通过 `WHISPER_PRELOAD=false`
  跳过模型预加载，整套用例十几秒跑完。

## 已知问题 / 待办

- [ ] 百度翻译 `54001`：需确认「通用文本翻译」服务已开通、账号已实名，密钥与 APP ID 属于同一应用。
- [ ] 说话人分离、会议纪要、RAG 检索为规划项，尚未实现。
- [ ] 批量接口读取服务端任意目录，仅适合本机 / 内网使用，公网部署需限制允许的根目录。
- [ ] 多语言批量（`languages` 传多个）当前只取第一个，其余在日志中提示忽略。
