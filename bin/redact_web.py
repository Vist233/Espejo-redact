#!/usr/bin/env python3
"""Google-Translate-style local Web UI for JOSE-Redact v2 (Zero-Torch ONNX INT8).

Run:
  pyenv shell Agent && python scripts/redact_web.py --port 8765
Open:
  http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import base64
import collections
import hmac
import json
import os
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.redact_rules import DeterministicRedactVault
from src.redact_runtime import JoseRedactOnnxEngine

DEFAULT_MODEL_DIR = ROOT / "models"

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>JOSE-Redact v2 — 本地实时脱敏测试台</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f8f9fa;
      --surface: #ffffff;
      --surface-alt: #f1f3f4;
      --border: #dadce0;
      --text: #202124;
      --text-muted: #5f6368;
      --accent: #1a73e8;
      --accent-soft: #e8f0fe;
      --accent-text: #174ea6;
      --danger: #d93025;
      --shadow: 0 1px 3px rgba(60, 64, 67, 0.12), 0 1px 2px rgba(60, 64, 67, 0.08);
      --radius: 12px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #141517;
        --surface: #1e2024;
        --surface-alt: #282b30;
        --border: #3c4043;
        --text: #e8eaed;
        --text-muted: #9aa0a6;
        --accent: #8ab4f8;
        --accent-soft: rgba(138, 180, 248, 0.16);
        --accent-text: #aecbfa;
        --shadow: 0 1px 4px rgba(0, 0, 0, 0.45);
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.5;
    }
    header {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 12px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: 10px;
    }
    .brand h1 {
      margin: 0;
      font-size: 19px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }
    .brand .meta {
      font-size: 12px;
      color: var(--text-muted);
      font-family: var(--mono);
    }
    .presets {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }
    .presets span {
      font-size: 12px;
      color: var(--text-muted);
      margin-right: 2px;
    }
    button {
      font-family: inherit;
      font-size: 13px;
      cursor: pointer;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      padding: 6px 12px;
      transition: background 0.12s ease, border-color 0.12s ease;
    }
    button:hover { background: var(--surface-alt); }
    button:focus-visible, textarea:focus-visible {
      outline: 2px solid var(--accent);
      outline-offset: 1px;
    }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 500;
    }
    @media (prefers-color-scheme: dark) {
      button.primary { color: #111315; }
    }
    button.primary:hover { opacity: 0.92; }
    button.chip {
      padding: 4px 10px;
      font-size: 12px;
      border-radius: 999px;
    }

    main {
      max-width: 1400px;
      margin: 20px auto 40px;
      padding: 0 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    .toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .segmented {
      display: inline-flex;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 3px;
      gap: 3px;
    }
    .segmented button {
      border: none;
      background: transparent;
      padding: 6px 14px;
      border-radius: 7px;
      font-weight: 500;
      color: var(--text-muted);
    }
    .segmented button.active {
      background: var(--accent-soft);
      color: var(--accent-text);
    }
    .options {
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
      font-size: 13px;
      color: var(--text-muted);
    }
    .options label {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      cursor: pointer;
      user-select: none;
    }

    /* Google-Translate-style side-by-side split card */
    .split-card {
      display: grid;
      grid-template-columns: 1fr 1fr;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
      min-height: 360px;
    }
    @media (max-width: 860px) {
      .split-card { grid-template-columns: 1fr; }
      .pane-right { border-left: none !important; border-top: 1px solid var(--border); }
    }
    .pane {
      display: flex;
      flex-direction: column;
      min-width: 0;
    }
    .pane-right {
      border-left: 1px solid var(--border);
      background: var(--surface-alt);
    }
    .pane-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 16px;
      border-bottom: 1px solid var(--border);
      background: var(--surface);
      gap: 8px;
      min-height: 46px;
    }
    .pane-title {
      font-size: 13px;
      font-weight: 600;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-family: var(--mono);
      background: var(--accent-soft);
      color: var(--accent-text);
      font-weight: 500;
    }
    .pane-actions {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    textarea.editor {
      flex: 1;
      width: 100%;
      min-height: 300px;
      border: none;
      resize: vertical;
      padding: 16px 18px;
      font-size: 16px;
      line-height: 1.65;
      font-family: inherit;
      color: var(--text);
      background: transparent;
    }
    .output-area {
      flex: 1;
      padding: 16px 18px;
      font-size: 16px;
      line-height: 1.65;
      white-space: pre-wrap;
      word-break: break-word;
      overflow-y: auto;
      min-height: 300px;
    }
    .output-placeholder {
      color: var(--text-muted);
    }
    .pane-foot {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 16px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-muted);
      background: var(--surface);
      gap: 8px;
    }

    /* Entity tag colors */
    .pill {
      display: inline-block;
      padding: 1px 6px;
      border-radius: 6px;
      font-family: var(--mono);
      font-size: 0.86em;
      font-weight: 600;
      margin: 0 1px;
      vertical-align: baseline;
      border: 1px solid transparent;
    }
    .mark-span {
      padding: 1px 4px;
      border-radius: 4px;
      font-weight: 500;
    }
    .lbl-PERSON { background: rgba(234, 67, 53, 0.14); color: #c5221f; border-color: rgba(234, 67, 53, 0.35); }
    .lbl-ORG_PRIVATE { background: rgba(251, 188, 4, 0.18); color: #9a6700; border-color: rgba(251, 188, 4, 0.45); }
    .lbl-CONTACT { background: rgba(26, 115, 232, 0.14); color: #1967d2; border-color: rgba(26, 115, 232, 0.35); }
    .lbl-ID_CREDENTIAL { background: rgba(161, 66, 244, 0.15); color: #7627bb; border-color: rgba(161, 66, 244, 0.35); }
    .lbl-LOCATION_EXACT { background: rgba(52, 168, 83, 0.15); color: #137333; border-color: rgba(52, 168, 83, 0.35); }
    .lbl-DOC_PROJECT_ID { background: rgba(0, 172, 193, 0.16); color: #007b83; border-color: rgba(0, 172, 193, 0.35); }
    .lbl-SECRET_TECH { background: rgba(232, 113, 10, 0.16); color: #b06000; border-color: rgba(232, 113, 10, 0.4); }
    .lbl-FINANCIAL_SENS { background: rgba(216, 27, 96, 0.14); color: #b80672; border-color: rgba(216, 27, 96, 0.35); }

    @media (prefers-color-scheme: dark) {
      .lbl-PERSON { color: #f28b82; }
      .lbl-ORG_PRIVATE { color: #fdd663; }
      .lbl-CONTACT { color: #8ab4f8; }
      .lbl-ID_CREDENTIAL { color: #d7aefb; }
      .lbl-LOCATION_EXACT { color: #81c995; }
      .lbl-DOC_PROJECT_ID { color: #78d9ec; }
      .lbl-SECRET_TECH { color: #fcad70; }
      .lbl-FINANCIAL_SENS { color: #ff8bcb; }
    }

    /* Bottom panels */
    .panels-grid {
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 16px;
    }
    @media (max-width: 960px) {
      .panels-grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .card-head {
      padding: 10px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 13px;
      font-weight: 600;
      color: var(--text-muted);
    }
    .card-body {
      padding: 12px 16px;
      font-size: 13px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      text-align: left;
      padding: 7px 8px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th { color: var(--text-muted); font-weight: 500; font-size: 12px; }
    td.mono { font-family: var(--mono); font-size: 12px; word-break: break-all; }
    .highlight-preview {
      padding: 10px 12px;
      background: var(--surface-alt);
      border-radius: 8px;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 14px;
      line-height: 1.7;
      margin-bottom: 12px;
    }
    .restore-box {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .restore-box textarea {
      width: 100%;
      min-height: 92px;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 13px;
      font-family: var(--mono);
      background: var(--surface-alt);
      color: var(--text);
      resize: vertical;
    }
    .restore-out {
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px dashed var(--border);
      background: var(--bg);
      white-space: pre-wrap;
      word-break: break-word;
      min-height: 64px;
      font-size: 14px;
    }
    .error-banner {
      display: none;
      padding: 8px 14px;
      border-radius: 8px;
      background: rgba(217, 48, 37, 0.12);
      color: var(--danger);
      font-size: 13px;
      border: 1px solid rgba(217, 48, 37, 0.3);
    }
    .error-banner.show { display: block; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>JOSE-Redact v2</h1>
      <span class="meta">39 MB ONNX INT8 · Zero-Torch Local CPU</span>
    </div>
    <div class="presets">
      <span>快速填入样例：</span>
      <button class="chip" data-preset="cn_doc">中文涉密合同</button>
      <button class="chip" data-preset="chat_research">对话调研（保主体）</button>
      <button class="chip" data-preset="code_clean">干净 Python 代码</button>
      <button class="chip" data-preset="en_med">英文病历</button>
      <button class="chip" data-preset="json_agent">JSON Agent 载荷</button>
    </div>
  </header>

  <main>
    <div class="toolbar">
      <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
        <div class="segmented" role="tablist" aria-label="脱敏模式">
          <button id="mode-doc" class="active" role="tab" aria-selected="true">[DOC] 文件脱敏</button>
          <button id="mode-chat" role="tab" aria-selected="false">[CHAT] 对话/Agent 脱敏</button>
        </div>
        <div class="segmented" role="tablist" aria-label="输入格式">
          <button id="fmt-text" class="active" role="tab" aria-selected="true">纯文本</button>
          <button id="fmt-json" role="tab" aria-selected="false">JSON 叶子值</button>
        </div>
      </div>

      <div class="options">
        <label><input type="checkbox" id="opt-rules" checked /> 启用 Layer-1 规则（密钥/证件/手机号）</label>
        <label><input type="checkbox" id="opt-live" checked /> 输入时实时脱敏</label>
        <button id="btn-run" class="primary">立即脱敏</button>
      </div>
    </div>

    <div id="err-box" class="error-banner" role="alert"></div>

    <section class="split-card" aria-label="左右对比脱敏区">
      <div class="pane pane-left">
        <div class="pane-head">
          <div class="pane-title">
            <span>原文输入</span>
            <span class="badge" id="mode-hint">DOC 模式：严格脱敏</span>
          </div>
          <div class="pane-actions">
            <input type="file" id="file-picker" accept=".txt,.md,.json,.csv,.log,.py" hidden />
            <button id="btn-upload">导入文件</button>
            <button id="btn-clear">清空</button>
          </div>
        </div>
        <textarea id="input-text" class="editor" placeholder="在这里输入或粘贴中文/英文文档、对话、代码或 JSON...&#10;左侧输入，右侧实时显示脱敏结果（Cmd/Ctrl+Enter 可手动立即触发）。"></textarea>
        <div class="pane-foot">
          <span id="char-count">0 字符</span>
          <span>PDF / Word 请先外部转为纯文本再粘贴或导入</span>
        </div>
      </div>

      <div class="pane pane-right">
        <div class="pane-head">
          <div class="pane-title">
            <span>脱敏结果</span>
            <span class="badge" id="perf-badge">待输入</span>
          </div>
          <div class="pane-actions">
            <button id="btn-copy">复制结果</button>
            <button id="btn-to-restore">送去还原测试</button>
          </div>
        </div>
        <div id="output-view" class="output-area" aria-live="polite">
          <span class="output-placeholder">脱敏后的文本和占位符会实时显示在这里……</span>
        </div>
        <div class="pane-foot">
          <span id="span-summary">0 处命中</span>
          <span>悬停占位符可查看对应原文与实体类别</span>
        </div>
      </div>
    </section>

    <section class="panels-grid">
      <div class="card">
        <div class="card-head">
          <span>命中详情与原文标注（检查漏脱 / 误伤）</span>
          <span id="table-count" style="font-weight:400;">0 项</span>
        </div>
        <div class="card-body">
          <div id="highlight-preview" class="highlight-preview" style="display:none;"></div>
          <div id="spans-empty" style="color:var(--text-muted);">暂无命中实体。</div>
          <table id="spans-table" style="display:none;">
            <thead>
              <tr>
                <th>类别</th>
                <th>原文片段</th>
                <th>确定性占位符</th>
                <th>字符区间</th>
              </tr>
            </thead>
            <tbody id="spans-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <span>本地无损还原验证（模拟 LLM 回复还原）</span>
          <button id="btn-reset-vault" class="chip">重置映射表</button>
        </div>
        <div class="card-body restore-box">
          <textarea id="restore-input" placeholder="把包含 {{PERSON_xxxxxxxx}} 等占位符的外部大模型回复粘贴到这里，下面会立即还原成原文..."></textarea>
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="color:var(--text-muted); font-size:12px;">当前映射表条目：<strong id="vault-size">0</strong></span>
            <button id="btn-do-restore">立即还原</button>
          </div>
          <div id="restore-output" class="restore-out" style="color:var(--text-muted);">还原结果会显示在这里……</div>
        </div>
      </div>
    </section>
  </main>

  <script>
    const PRESETS = {
      cn_doc: {
        mode: "doc",
        isJson: false,
        text: "【绝密★3年】发文字号：国科密发〔2026〕48号\n甲方：北京星海量子科技有限公司（统一社会信用代码 91110108MA01K8X23P）\n经办人：沈文博，身份证号 11010519900307231X，手机 139 1028 4476\n办公地址：北京市海淀区中关村东路66号世纪科贸大厦B座1804室\n合同总金额：人民币 380万元，严格遵循 GB/T 39786-2021 信息安全标准。"
      },
      chat_research: {
        mode: "chat",
        isJson: false,
        text: "帮我调研一下华为和 NVIDIA 最新一季度的财报对比，写完摘要发我邮箱 alice.chen@acme-internal.cn。\n顺便帮我查下测试环境的接口报错，token 是 sk-proj-abc12345678901234567890，代码里的 element_token 和 OPENAI_API_KEY 变量名不要改。"
      },
      code_clean: {
        mode: "chat",
        isJson: false,
        text: "def compute_token_score(element_token: str, threshold: float = 0.85) -> bool:\n    \"\"\"Verify normal open-source code produces 0 false positives.\"\"\"\n    api_key_env = \"OPENAI_API_KEY\"\n    endpoint = \"https://api.example.com/v1/health\"\n    return len(element_token) > 0 and threshold >= 0.5\n"
      },
      en_med: {
        mode: "doc",
        isJson: false,
        text: "Patient: Margaret Holloway\nDOB: 04/19/1978\nSSN: 412-88-3910\nAddress: 742 Evergreen Terrace, Apt 4B, Springfield, IL 62704\nAttending Physician: Dr. Rajesh Patel\nPhone: (217) 555-0194\nNotes: Follow-up MRI scheduled next Tuesday."
      },
      json_agent: {
        mode: "chat",
        isJson: true,
        text: JSON.stringify({
          user: "张明",
          company_to_research: "字节跳动",
          reply_to: "zhangming@private-corp.cn",
          debug_dsn: "postgresql://admin:Sup3rS3cret@10.24.8.15:5432/prod_db",
          keep_var: "element_token"
        }, null, 2)
      }
    };

    const state = {
      mode: "doc",
      isJson: false,
      lastRedacted: "",
      vault: {},
      sessionId: "sess_" + Math.random().toString(36).slice(2, 10),
      timer: null,
      controller: null
    };

    const $ = (id) => document.getElementById(id);
    const inputEl = $("input-text");
    const outputEl = $("output-view");
    const errBox = $("err-box");

    function showError(msg) {
      if (!msg) {
        errBox.textContent = "";
        errBox.classList.remove("show");
      } else {
        errBox.textContent = msg;
        errBox.classList.add("show");
      }
    }

    function updateModeUI() {
      $("mode-doc").classList.toggle("active", state.mode === "doc");
      $("mode-doc").setAttribute("aria-selected", String(state.mode === "doc"));
      $("mode-chat").classList.toggle("active", state.mode === "chat");
      $("mode-chat").setAttribute("aria-selected", String(state.mode === "chat"));
      $("mode-hint").textContent = state.mode === "doc"
        ? "DOC 模式：严格文件脱敏"
        : "CHAT 模式：保留调研主体与代码变量";

      $("fmt-text").classList.toggle("active", !state.isJson);
      $("fmt-text").setAttribute("aria-selected", String(!state.isJson));
      $("fmt-json").classList.toggle("active", state.isJson);
      $("fmt-json").setAttribute("aria-selected", String(state.isJson));
    }

    function renderRedactedOutput(redacted, vaultMap) {
      outputEl.textContent = "";
      if (!redacted) {
        const span = document.createElement("span");
        span.className = "output-placeholder";
        span.textContent = "脱敏后的文本和占位符会实时显示在这里……";
        outputEl.appendChild(span);
        return;
      }
      const re = /\{\{([A-Z_]+)_([0-9a-f]{8})\}\}/g;
      let lastIdx = 0;
      let match;
      while ((match = re.exec(redacted)) !== null) {
        if (match.index > lastIdx) {
          outputEl.appendChild(document.createTextNode(redacted.slice(lastIdx, match.index)));
        }
        const ph = match[0];
        const label = match[1];
        const pill = document.createElement("span");
        pill.className = `pill lbl-${label}`;
        pill.textContent = ph;
        const raw = vaultMap[ph];
        pill.title = raw ? `${label} | 原文: ${raw}` : label;
        outputEl.appendChild(pill);
        lastIdx = re.lastIndex;
      }
      if (lastIdx < redacted.length) {
        outputEl.appendChild(document.createTextNode(redacted.slice(lastIdx)));
      }
    }

    function renderSourceHighlights(rawText, spans) {
      const box = $("highlight-preview");
      box.textContent = "";
      if (!rawText || !spans || spans.length === 0 || state.isJson) {
        box.style.display = "none";
        return;
      }
      box.style.display = "block";
      let cursor = 0;
      for (const sp of spans) {
        if (sp.start > cursor) {
          box.appendChild(document.createTextNode(rawText.slice(cursor, sp.start)));
        }
        const mark = document.createElement("span");
        mark.className = `mark-span lbl-${sp.label}`;
        mark.textContent = rawText.slice(sp.start, sp.end);
        mark.title = `${sp.label} -> ${sp.placeholder}`;
        box.appendChild(mark);
        cursor = sp.end;
      }
      if (cursor < rawText.length) {
        box.appendChild(document.createTextNode(rawText.slice(cursor)));
      }
    }

    function renderSpansTable(spans, vaultMap) {
      const tbody = $("spans-tbody");
      tbody.textContent = "";
      const entries = spans && spans.length > 0
        ? spans
        : Object.entries(vaultMap || {}).map(([ph, raw]) => ({
            label: ph.replace(/^\{\{|_[0-9a-f]{8}\}\}$/g, ""),
            text: raw,
            placeholder: ph,
            start: "-",
            end: "-"
          }));

      $("table-count").textContent = `${entries.length} 项`;
      if (entries.length === 0) {
        $("spans-table").style.display = "none";
        $("spans-empty").style.display = "block";
        return;
      }
      $("spans-empty").style.display = "none";
      $("spans-table").style.display = "table";

      for (const sp of entries) {
        const tr = document.createElement("tr");

        const tdLbl = document.createElement("td");
        const badge = document.createElement("span");
        badge.className = `pill lbl-${sp.label}`;
        badge.textContent = sp.label;
        tdLbl.appendChild(badge);

        const tdRaw = document.createElement("td");
        tdRaw.textContent = sp.text;

        const tdPh = document.createElement("td");
        tdPh.className = "mono";
        tdPh.textContent = sp.placeholder;

        const tdPos = document.createElement("td");
        tdPos.className = "mono";
        tdPos.textContent = sp.start === "-" ? "JSON" : `[${sp.start}:${sp.end}]`;

        tr.append(tdLbl, tdRaw, tdPh, tdPos);
        tbody.appendChild(tr);
      }
    }

    async function runRedact() {
      const text = inputEl.value;
      $("char-count").textContent = `${text.length} 字符`;
      showError("");

      if (!text.trim()) {
        state.lastRedacted = "";
        renderRedactedOutput("", {});
        renderSourceHighlights("", []);
        renderSpansTable([], {});
        $("perf-badge").textContent = "待输入";
        $("span-summary").textContent = "0 处命中";
        return;
      }

      if (state.controller) state.controller.abort();
      state.controller = new AbortController();

      try {
        const resp = await fetch("/api/redact", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: state.controller.signal,
          body: JSON.stringify({
            text,
            mode: state.mode,
            is_json: state.isJson,
            use_rules: $("opt-rules").checked,
            session_id: state.sessionId
          })
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(data.error || "脱敏请求失败");
          return;
        }
        state.lastRedacted = data.redacted;
        state.vault = data.vault || {};
        $("vault-size").textContent = String(Object.keys(state.vault).length);
        $("perf-badge").textContent = `${data.elapsed_ms.toFixed(1)} ms`;
        const hitCount = state.isJson ? Object.keys(data.turn_vault || {}).length : (data.spans || []).length;
        $("span-summary").textContent = `${hitCount} 处命中`;

        renderRedactedOutput(data.redacted, state.vault);
        renderSourceHighlights(text, data.spans || []);
        renderSpansTable(data.spans || [], data.turn_vault || {});
      } catch (err) {
        if (err.name !== "AbortError") {
          showError(`请求出错：${err.message}`);
        }
      }
    }

    function scheduleRedact() {
      $("char-count").textContent = `${inputEl.value.length} 字符`;
      if (!$("opt-live").checked) return;
      clearTimeout(state.timer);
      state.timer = setTimeout(runRedact, 140);
    }

    async function runRestore() {
      const raw = $("restore-input").value;
      const outEl = $("restore-output");
      if (!raw) {
        outEl.style.color = "var(--text-muted)";
        outEl.textContent = "还原结果会显示在这里……";
        return;
      }
      try {
        const resp = await fetch("/api/restore", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: raw, session_id: state.sessionId })
        });
        const data = await resp.json();
        outEl.style.color = "var(--text)";
        outEl.textContent = data.restored;
      } catch (err) {
        showError(`还原失败：${err.message}`);
      }
    }

    // Event bindings
    inputEl.addEventListener("input", scheduleRedact);
    inputEl.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        runRedact();
      }
    });

    $("mode-doc").addEventListener("click", () => { state.mode = "doc"; updateModeUI(); runRedact(); });
    $("mode-chat").addEventListener("click", () => { state.mode = "chat"; updateModeUI(); runRedact(); });
    $("fmt-text").addEventListener("click", () => { state.isJson = false; updateModeUI(); runRedact(); });
    $("fmt-json").addEventListener("click", () => { state.isJson = true; updateModeUI(); runRedact(); });
    $("opt-rules").addEventListener("change", runRedact);
    $("btn-run").addEventListener("click", runRedact);

    $("btn-clear").addEventListener("click", () => {
      inputEl.value = "";
      runRedact();
      inputEl.focus();
    });

    $("btn-copy").addEventListener("click", async () => {
      if (!state.lastRedacted) return;
      try {
        await navigator.clipboard.writeText(state.lastRedacted);
        const btn = $("btn-copy");
        btn.textContent = "已复制";
        setTimeout(() => { btn.textContent = "复制结果"; }, 1200);
      } catch {
        showError("浏览器拒绝了剪贴板访问，请手动选中右侧文本复制。");
      }
    });

    $("btn-to-restore").addEventListener("click", () => {
      if (!state.lastRedacted) return;
      $("restore-input").value = state.lastRedacted;
      runRestore();
    });

    $("restore-input").addEventListener("input", runRestore);
    $("btn-do-restore").addEventListener("click", runRestore);

    $("btn-reset-vault").addEventListener("click", async () => {
      await fetch("/api/reset-vault", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId })
      });
      state.vault = {};
      $("vault-size").textContent = "0";
      $("restore-output").textContent = "映射表已清空。";
      runRedact();
    });

    $("btn-upload").addEventListener("click", () => $("file-picker").click());
    $("file-picker").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const text = await file.text();
      inputEl.value = text;
      if (file.name.endsWith(".json")) {
        state.isJson = true;
        updateModeUI();
      }
      runRedact();
      e.target.value = "";
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        state.mode = p.mode;
        state.isJson = p.isJson;
        inputEl.value = p.text;
        updateModeUI();
        runRedact();
      });
    });

    updateModeUI();
  </script>
</body>
</html>
"""


MAX_BODY_BYTES = 131_072  # 128 KB hard cap
MAX_TEXT_CHARS = 50_000
MAX_SESSIONS = 64
SESSION_TTL_SEC = 1800.0
MAX_VAULT_ENTRIES = 256


class SecurityGuard:
    """In-memory Basic Auth, brute-force lockout, and per-IP sliding-window rate limiter."""

    def __init__(
        self,
        auth_user: str | None = None,
        auth_pass: str | None = None,
        redact_rpm: int = 30,
        global_rpm: int = 120,
        max_auth_fails: int = 8,
        lockout_sec: float = 300.0,
    ) -> None:
        self.auth_user = auth_user or ""
        self.auth_pass = auth_pass or ""
        self.auth_enabled = bool(self.auth_pass)
        self.redact_rpm = redact_rpm
        self.global_rpm = global_rpm
        self.max_auth_fails = max_auth_fails
        self.lockout_sec = lockout_sec
        self._lock = threading.Lock()
        self._global_hits: dict[str, collections.deque[float]] = {}
        self._redact_hits: dict[str, collections.deque[float]] = {}
        self._auth_fails: dict[str, collections.deque[float]] = {}
        self._locked_until: dict[str, float] = {}

    def _prune_and_check(self, bucket: dict[str, collections.deque[float]], ip: str, limit: int, window: float, now: float) -> bool:
        dq = bucket.get(ip)
        if dq is None:
            if len(bucket) > 2048:
                bucket.clear()
            dq = collections.deque()
            bucket[ip] = dq
        cutoff = now - window
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= limit:
            return False
        dq.append(now)
        return True

    def is_locked_out(self, ip: str) -> float:
        now = time.monotonic()
        with self._lock:
            until = self._locked_until.get(ip, 0.0)
            if until > now:
                return until - now
            self._locked_until.pop(ip, None)
            return 0.0

    def check_auth(self, ip: str, auth_header: str | None) -> tuple[bool, float]:
        if not self.auth_enabled:
            return True, 0.0
        rem = self.is_locked_out(ip)
        if rem > 0:
            return False, rem
        ok = False
        if auth_header and auth_header.startswith("Basic "):
            try:
                decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
                user, _, pwd = decoded.partition(":")
                u_ok = hmac.compare_digest(user, self.auth_user)
                p_ok = hmac.compare_digest(pwd, self.auth_pass)
                ok = u_ok and p_ok
            except Exception:
                ok = False
        if ok:
            with self._lock:
                self._auth_fails.pop(ip, None)
            return True, 0.0
        now = time.monotonic()
        with self._lock:
            dq = self._auth_fails.setdefault(ip, collections.deque())
            cutoff = now - self.lockout_sec
            while dq and dq[0] < cutoff:
                dq.popleft()
            dq.append(now)
            if len(dq) >= self.max_auth_fails:
                self._locked_until[ip] = now + self.lockout_sec
                dq.clear()
                return False, self.lockout_sec
        return False, 0.0

    def allow_request(self, ip: str, is_redact: bool = False) -> bool:
        now = time.monotonic()
        with self._lock:
            if not self._prune_and_check(self._global_hits, ip, self.global_rpm, 60.0, now):
                return False
            if is_redact and not self._prune_and_check(self._redact_hits, ip, self.redact_rpm, 60.0, now):
                return False
            return True


class RedactAppState:
    def __init__(self, model_dir: Path, threads: int = 4, max_inflight: int = 4) -> None:
        onnx_path = model_dir / "jose_redact_v2_12L_int8.onnx"
        remapper_path = model_dir / "jose_redact_v2_12L_remapper.json"
        tok_path = model_dir / "tokenizer.json"
        for p in (onnx_path, remapper_path, tok_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing model artifact: {p}")
        t0 = time.perf_counter()
        self.engine = JoseRedactOnnxEngine(
            onnx_path=onnx_path,
            remapper_path=remapper_path,
            tokenizer_json_path=tok_path,
            use_layer1_rules=True,
            intra_op_threads=threads,
        )
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self._lock = threading.Lock()
        self._inflight = threading.BoundedSemaphore(max(1, max_inflight))
        self._vaults: collections.OrderedDict[str, tuple[DeterministicRedactVault, float]] = collections.OrderedDict()

    def _evict_stale(self, now: float) -> None:
        stale = [k for k, (_, ts) in self._vaults.items() if now - ts > SESSION_TTL_SEC]
        for k in stale:
            self._vaults.pop(k, None)
        while len(self._vaults) > MAX_SESSIONS:
            self._vaults.popitem(last=False)

    def get_vault(self, session_id: str) -> DeterministicRedactVault:
        now = time.monotonic()
        self._evict_stale(now)
        entry = self._vaults.get(session_id)
        if entry is None:
            v = DeterministicRedactVault()
        else:
            v = entry[0]
            self._vaults.move_to_end(session_id)
        self._vaults[session_id] = (v, now)
        if len(v._placeholder_to_raw) > MAX_VAULT_ENTRIES:
            v._placeholder_to_raw.clear()
            v._raw_to_placeholder.clear()
        return v

    def reset_vault(self, session_id: str) -> None:
        with self._lock:
            self._vaults[session_id] = (DeterministicRedactVault(), time.monotonic())

    def redact(
        self,
        text: str,
        mode: str,
        is_json: bool,
        use_rules: bool,
        session_id: str,
    ) -> dict[str, Any]:
        if not self._inflight.acquire(blocking=False):
            raise RuntimeError("BUSY")
        try:
            with self._lock:
                vault = self.get_vault(session_id)
                turn_vault = DeterministicRedactVault()
                prev_rules = self.engine.use_layer1_rules
                self.engine.use_layer1_rules = use_rules
                t0 = time.perf_counter()
                try:
                    if is_json:
                        redacted, _ = self.engine.redact_json(text, mode=mode, vault=vault)
                        spans_out = []
                        for ph in dict.fromkeys(re.findall(r"\{\{[A-Z_]+_[0-9a-f]{8}\}\}", redacted)):
                            raw_val = vault._placeholder_to_raw.get(ph)
                            if raw_val is not None:
                                turn_vault._placeholder_to_raw[ph] = raw_val
                    else:
                        redacted, spans, _ = self.engine.redact_text(text, mode=mode, vault=vault)
                        spans_out = [
                            {
                                "start": sp.start,
                                "end": sp.end,
                                "label": sp.label,
                                "text": sp.text,
                                "placeholder": vault.placeholder_for(sp.label, sp.text),
                            }
                            for sp in spans
                        ]
                        for sp in spans:
                            turn_vault.placeholder_for(sp.label, sp.text)
                finally:
                    self.engine.use_layer1_rules = prev_rules
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "redacted": redacted,
                    "spans": spans_out,
                    "elapsed_ms": elapsed_ms,
                    "vault": dict(vault._placeholder_to_raw),
                    "turn_vault": dict(turn_vault._placeholder_to_raw),
                }
        finally:
            self._inflight.release()

    def restore(self, text: str, session_id: str) -> str:
        with self._lock:
            vault = self.get_vault(session_id)
            return vault.restore(text)


class HardenedHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32


def make_handler(app: RedactAppState, guard: SecurityGuard):
    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(15.0)

        def _client_ip(self) -> str:
            return self.client_address[0] if self.client_address else "unknown"

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
            )
            self.send_header("Cache-Control", "no-store")

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_security_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _check_access(self, is_redact: bool = False) -> bool:
            ip = self._client_ip()
            ok, lockout_rem = guard.check_auth(ip, self.headers.get("Authorization"))
            if not ok:
                if lockout_rem > 0:
                    self._send_json(
                        {"error": "Too many failed authentication attempts. Try again later."},
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(int(lockout_rem) + 1)},
                    )
                else:
                    body = b"Authentication required."
                    self.send_response(HTTPStatus.UNAUTHORIZED)
                    self.send_header("WWW-Authenticate", 'Basic realm="JOSE-Redact v2"')
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self._send_security_headers()
                    self.end_headers()
                    self.wfile.write(body)
                return False
            if not guard.allow_request(ip, is_redact=is_redact):
                self._send_json(
                    {"error": "Rate limit exceeded. Slow down and retry."},
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                    extra_headers={"Retry-After": "10"},
                )
                return False
            return True

        def _read_json(self) -> tuple[dict[str, Any] | None, int | None]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None, HTTPStatus.BAD_REQUEST
            if length < 0 or length > MAX_BODY_BYTES:
                return None, HTTPStatus.REQUEST_ENTITY_TOO_LARGE
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
                return (data if isinstance(data, dict) else None), None
            except Exception:
                return None, HTTPStatus.BAD_REQUEST

        def do_GET(self) -> None:
            if not self._check_access(is_redact=False):
                return
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/health":
                self._send_json({"ok": True, "load_ms": round(app.load_ms, 1)})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            is_redact = self.path == "/api/redact"
            if not self._check_access(is_redact=is_redact):
                return
            body, err_status = self._read_json()
            if err_status is not None or body is None:
                msg = "Payload exceeds 128 KB limit." if err_status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE else "Invalid request JSON."
                self._send_json({"error": msg}, status=err_status or HTTPStatus.BAD_REQUEST)
                return

            session_id = str(body.get("session_id") or "default")[:64]

            if is_redact:
                text = str(body.get("text") or "")
                if len(text) > MAX_TEXT_CHARS:
                    self._send_json({"error": f"文本长度超过上限（最多 {MAX_TEXT_CHARS} 字符）"}, status=HTTPStatus.BAD_REQUEST)
                    return
                mode = str(body.get("mode") or "doc")
                if mode not in ("doc", "chat"):
                    self._send_json({"error": f"Unsupported mode: {mode}"}, status=HTTPStatus.BAD_REQUEST)
                    return
                is_json = bool(body.get("is_json", False))
                use_rules = bool(body.get("use_rules", True))
                try:
                    result = app.redact(text, mode, is_json, use_rules, session_id)
                except RuntimeError as e:
                    if str(e) == "BUSY":
                        self._send_json({"error": "服务繁忙，请稍后重试。"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    self._send_json({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                except json.JSONDecodeError as e:
                    self._send_json({"error": f"输入不是合法 JSON：{e}"}, status=HTTPStatus.BAD_REQUEST)
                    return
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_json(result)
                return

            if self.path == "/api/restore":
                text = str(body.get("text") or "")
                if len(text) > MAX_TEXT_CHARS:
                    self._send_json({"error": "文本过长"}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"restored": app.restore(text, session_id)})
                return

            if self.path == "/api/reset-vault":
                app.reset_vault(session_id)
                self._send_json({"ok": True})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="JOSE-Redact v2 Google-Translate-style Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-inflight", type=int, default=4, help="Max concurrent inference requests")
    parser.add_argument("--rate-limit", type=int, default=30, help="Max /api/redact requests per IP per minute")
    parser.add_argument("--auth-user", default=os.environ.get("JOSE_AUTH_USER", "jose"), help="HTTP Basic Auth username")
    parser.add_argument("--auth-pass", default=os.environ.get("JOSE_AUTH_PASS", ""), help="HTTP Basic Auth password (enables auth if non-empty)")
    args = parser.parse_args()

    app = RedactAppState(args.model_dir, threads=args.threads, max_inflight=args.max_inflight)
    guard = SecurityGuard(
        auth_user=args.auth_user,
        auth_pass=args.auth_pass,
        redact_rpm=args.rate_limit,
    )
    server = HardenedHTTPServer((args.host, args.port), make_handler(app, guard))
    auth_mode = f"BasicAuth(user={args.auth_user})" if guard.auth_enabled else "open(local)"
    print(
        f"JOSE-Redact v2 Web UI ready at http://{args.host}:{args.port} "
        f"(model loaded in {app.load_ms:.0f} ms, zero Torch, auth={auth_mode}, rpm={args.rate_limit})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
