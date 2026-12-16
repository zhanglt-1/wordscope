#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
必应词典本地代理（零依赖，仅用 Python 标准库）

启动：
    python bing_proxy.py
    （可选指定端口：python bing_proxy.py 9000）

然后保持窗口开启，双击打开 index.html 即可。
前端页面会自动探测 http://127.0.0.1:8765，
可用时单词查询走必应词典真实数据（音标/发音/释义/词形/例句/同根词），
不可用时自动回退到开源词典 + AI 方案。

同根词中文释义采用自动多级回退，全程无需人工干预：
    必应词典 -> 有道词典 -> DeepSeek AI（仅当前两级都查不到时）

接口：
    GET  /ping                -> 健康检查
    GET  /api/dict?word=xxx   -> 必应词典结构化 JSON
"""

import sys
import json
import re
import html as htmllib
import urllib.request
import urllib.parse
import time
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor

# ---------------- 配置 ----------------
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
BING_URL = "https://cn.bing.com/dict/search?q={q}&FORM=BDVSP6&cc=cn"
BING_ORIGIN = "https://cn.bing.com"
YOUDAO_URL = "https://dict.youdao.com/w/eng/{q}/"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
TIMEOUT = 15
CACHE_TTL = 86400  # 24 小时
_cache = {}
_executor = ThreadPoolExecutor(max_workers=8)

# 读取 DeepSeek key（与脚本同目录的 api_key 文件）用于 AI 兜底
try:
    _KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_key")
    API_KEY = open(_KEY_FILE, encoding="utf-8").read().strip()
except Exception:
    API_KEY = ""
AI_MODEL = "deepseek-flash"

# 词性归一化：中文全称 / 【名】等 -> 英文缩写
POS_MAP = {
    "名词": "n.", "动词": "v.", "形容词": "adj.", "副词": "adv.",
    "代词": "pron.", "介词": "prep.", "连词": "conj.", "感叹词": "int.",
    "数词": "num.", "冠词": "art.", "助动词": "aux.", "前缀": "pref.",
    "后缀": "suff.", "缩写": "abbr.", "及物动词": "vt.", "不及物动词": "vi.",
}
POS_VALID = {"n.", "v.", "adj.", "adv.", "pron.", "prep.", "conj.", "int.",
             "num.", "art.", "aux.", "vt.", "vi.", "pref.", "suff.", "abbr.",
             "phr.", "comb."}
# 单字缩写（【名】/（动）等）
POS_SHORT = {"名": "n.", "动": "v.", "形": "adj.", "副": "adv.", "代": "pron.",
             "介": "prep.", "连": "conj.", "叹": "int.", "数": "num.", "冠": "art."}


def normalize_pos(pos):
    """把任意来源的词性统一成英文缩写，如 adj./n./v."""
    p = strip_tags(pos or "").strip()
    if not p:
        return ""
    if p in POS_VALID:
        return p
    if p in POS_MAP:
        return POS_MAP[p]
    # 【名】/ (adj.) / adj / n / v 等
    bracket = re.search(r"[【\[\(]([^】\]\)]+)[】\]\)]", p)
    if bracket:
        b = bracket.group(1)
        if b in POS_MAP:
            return POS_MAP[b]
        if b in POS_SHORT:
            return POS_SHORT[b]
    bare = p.lower().rstrip(".")
    if bare in {x.rstrip(".") for x in POS_VALID}:
        return bare + "."
    for zh, en in POS_MAP.items():
        if zh in p:
            return en
    return p


# ---------------- 工具 ----------------
def strip_tags(s):
    if not s:
        return ""
    s = re.sub(r"<[^>]+>", "", s)
    s = htmllib.unescape(s)
    s = s.replace("\u00a0", " ").replace("\u3000", " ")
    return re.sub(r"\s+", " ", s).strip()


def fetch_page(word):
    url = BING_URL.format(q=urllib.parse.quote(word))
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    })
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def cached_page(word):
    key = word.lower()
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return hit[1]
    page = fetch_page(word)
    _cache[key] = (time.time(), page)
    return page


# ---------------- 解析器 ----------------
def parse_phonetics(page):
    us = re.search(r'class="hd_prUS[^"]*"[^>]*>[^\[]*\[([^\]]+)\]', page)
    uk = re.search(r'class="hd_pr(?!US)[^"]*"[^>]*>[^\[]*\[([^\]]+)\]', page)
    links = re.findall(r'data-mp3link="([^"]+)"', page)
    def full(p):
        return BING_ORIGIN + htmllib.unescape(p) if p.startswith("/") else htmllib.unescape(p)
    return {
        "phonetic_us": "[" + us.group(1).strip() + "]" if us else "",
        "phonetic_uk": "[" + uk.group(1).strip() + "]" if uk else "",
        "audio_us": full(links[0]) if len(links) > 0 else "",
        "audio_uk": full(links[1]) if len(links) > 1 else "",
    }


def parse_definitions(page):
    """头部简要释义：<ul><li><span class=pos>v.</span><span class=def>...</span></li>"""
    out = []
    m = re.search(r"<ul>(.*?)</ul>", page, re.S)
    if not m:
        return out
    for li in re.findall(r"<li>(.*?)</li>", m.group(1), re.S):
        pos_m = re.search(r'<span class="pos([^"]*)"[^>]*>(.*?)</span>', li, re.S)
        if not pos_m:
            continue
        pos_cls, pos_txt = pos_m.group(1), strip_tags(pos_m.group(2))
        # 跳过「网络释义」类，保留标准词性
        if "web" in pos_cls or pos_txt in ("网络", "Web", "web"):
            continue
        # 去掉 pos 标签后，取整个 li 的纯文本作为释义（必应把释义拆成多个 <a>/<span>）
        rest = li.replace(pos_m.group(0), "")
        meaning = strip_tags(rest)
        if not meaning:
            continue
        out.append({"pos": normalize_pos(pos_txt), "meaning": meaning})
    # 去重
    seen, uniq = set(), []
    for d in out:
        k = (d["pos"], d["meaning"])
        if k not in seen:
            seen.add(k)
            uniq.append(d)
    return uniq[:8]


def parse_forms(page, primary_pos):
    """词形变化：<div class=hd_if> 里的 label：value"""
    block = re.search(r'<div class="hd_if">(.*?)</div>', page, re.S)
    items = []
    if block:
        pairs = re.findall(
            r'<span class="b_primtxt">([^<:：]+)[:：]\s*</span>\s*<a[^>]*>([^<]+)</a>',
            block.group(1), re.S)
        for label, value in pairs:
            label, value = strip_tags(label), strip_tags(value)
            if value:
                items.append({"label": label, "value": value})
    if not items:
        return []
    return [{"pos": primary_pos, "meaning": "", "items": items}]


def parse_examples(page):
    seg = page.split('id="sentenceSeg"', 1)
    if len(seg) < 2:
        return []
    body = seg[1]
    parts = re.split(r'<div class="se_li">', body)[1:]
    out = []
    for p in parts[:5]:
        en = re.search(r'<div class="sen_en[^"]*"[^>]*>(.*?)</div>', p, re.S)
        cn = re.search(r'<div class="sen_cn[^"]*"[^>]*>(.*?)</div>', p, re.S)
        if not en:
            continue
        en_txt = strip_tags(en.group(1))
        cn_txt = strip_tags(cn.group(1)) if cn else ""
        if en_txt:
            out.append({"en": en_txt, "zh": cn_txt})
    return out[:4]


def stem_key(word):
    w = word.lower()
    return w[:max(4, len(w) - 2)]


def parse_cognate_candidates(page, word, exclude_forms):
    """同根词候选：页面中含词干的其他英文词条链接"""
    key = stem_key(word)
    cands = set()
    for m in re.finditer(r'/dict/search\?q=([A-Za-z][A-Za-z_-]*)&', page):
        w = urllib.parse.unquote(m.group(1)).lower()
        if (w != word.lower() and w.startswith(key)
                and abs(len(w) - len(word)) <= 8
                and w not in exclude_forms
                and len(w) >= 4):
            cands.add(w)
    return sorted(cands)[:6]


def youdao_brief(word):
    """有道词典：取词性 + 中文释义。返回 (pos, meaning)"""
    try:
        req = urllib.request.Request(YOUDAO_URL.format(q=urllib.parse.quote(word)),
                                     headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            page = resp.read().decode("utf-8", errors="ignore")
        m = re.search(r'<div class="trans-container">(.*?)</div>', page, re.S)
        if not m:
            return "", ""
        for li in re.findall(r"<li>(.*?)</li>", m.group(1), re.S):
            txt = strip_tags(li)
            # 形如 "adj. 创造（性）的..." 或 "n. 创作者..."
            pm = re.match(r"^([a-zA-Z.]+)\s+(.+)$", txt)
            if pm and len(pm.group(2)) > 1:
                return normalize_pos(pm.group(1)), pm.group(2).strip()
        return "", ""
    except Exception:
        return "", ""


def youdao_family(word):
    """有道「同根词」板块：直接返回 [{pos, word, meaning}]，自带词性与中文释义"""
    try:
        req = urllib.request.Request(YOUDAO_URL.format(q=urllib.parse.quote(word)),
                                     headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            page = resp.read().decode("utf-8", errors="ignore")
        i = page.find('id="relWordTab"')
        if i < 0:
            return []
        j = page.find('id="discriminate"', i)
        seg = page[i:j if j > i else i + 5000]
        # 词性是独立文本节点，延续到后续未标注词性的条目
        tokens = re.split(r'(<p class="wordGroup">.*?</p>)', seg, flags=re.S)
        fam, cur_pos = [], ""
        for tk in tokens:
            pm = re.match(r'\s*(adj|adv|n|v|vt|vi|prep|conj|pron|art|num)\.\s*$', tk)
            if pm and "<p" not in tk:
                cur_pos = pm.group(1) + "."
            if '<p class="wordGroup">' in tk:
                wm = re.search(r'/w/eng/([^/#]+)/', tk)
                if not wm:
                    continue
                w = urllib.parse.unquote(wm.group(1)).lower()
                # 去掉词根行与标签，取中文释义
                zh = strip_tags(tk)
                zh = re.sub(r"^词根[:：]?\s*", "", zh).strip()
                # wordGroup 里的英文词是链接文本，strip 后会残留在开头，去掉它
                zh = re.sub(r"^" + re.escape(w) + r"\s+", "", zh, flags=re.I).strip()
                if (not zh or w == word.lower() or zh.startswith("词根")
                        or zh.lower() == w.lower()):
                    continue
                fam.append({"word": w, "pos": normalize_pos(cur_pos), "meaning": zh})
        return fam
    except Exception:
        return []


def ai_brief(word):
    """DeepSeek AI 兜底：仅当词典都查不到时调用。返回 (pos, meaning)"""
    if not API_KEY:
        return "", ""
    try:
        body = {
            "model": AI_MODEL,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "你是英汉词典助手，只输出 JSON。"},
                {"role": "user", "content":
                    '给出英文单词 "%s" 的词性缩写和中文释义，只返回 JSON：'
                    '{"pos":"adj.","meaning":"中文释义"}。pos 必须是英文缩写如 n./v./adj./adv.' % word}
            ],
            "max_tokens": 200, "temperature": 0.2
        }
        req = urllib.request.Request(DEEPSEEK_URL, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + API_KEY})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = data["choices"][0]["message"]["content"] or ""
        txt = re.sub(r"^```(?:json)?\s*", "", txt).replace("```", "").strip()
        obj = json.loads(txt)
        return normalize_pos(obj.get("pos", "")), strip_tags(obj.get("meaning", ""))
    except Exception:
        return "", ""


def parse_brief(word):
    """中文释义自动多级回退：必应 -> 有道 -> AI"""
    # ① 必应
    try:
        page = cached_page(word)
        defs = parse_definitions(page)
        if defs and defs[0]["meaning"]:
            return word, normalize_pos(defs[0]["pos"]), defs[0]["meaning"]
    except Exception:
        pass
    # ② 有道
    pos, meaning = youdao_brief(word)
    if meaning:
        return word, pos, meaning
    # ③ AI 兜底
    pos, meaning = ai_brief(word)
    return word, pos, meaning


def build_family(candidates, headword=""):
    """同根词自动获取：
       ① 有道「同根词」板块（自带词性+中文释义，最全）
       ② 必应页面关联词（中文释义走 必应→有道→AI 回退）
       全程自动，无需人工触发。"""
    fam = youdao_family(headword) if headword else []
    seen = {f["word"].lower() for f in fam}

    # 必应关联词补充：只补有道没覆盖到的
    extra = [w for w in candidates if w.lower() not in seen]
    if extra:
        results = list(_executor.map(parse_brief, extra))
        for w, pos, meaning in results:
            if w.lower() not in seen and meaning:
                fam.append({"word": w, "pos": pos, "meaning": meaning})
                seen.add(w.lower())

    # 对缺中文释义的条目用 AI 兜底
    need_ai = [f for f in fam if not f["meaning"] and API_KEY]
    if need_ai:
        fixes = list(_executor.map(lambda f: ai_brief(f["word"]), need_ai))
        for f, (pos, meaning) in zip(need_ai, fixes):
            if meaning:
                f["meaning"] = meaning
                if not f["pos"]:
                    f["pos"] = pos

    for f in fam:
        f["pos"] = normalize_pos(f.get("pos", ""))
    return fam[:12]


def query_word(word):
    word = word.strip()
    if not word:
        return {"ok": False, "error": "empty word"}
    if not re.fullmatch(r"[A-Za-z][A-Za-z' -]{0,60}", word):
        return {"ok": False, "error": "invalid word"}
    try:
        page = cached_page(word)
    except Exception as e:
        return {"ok": False, "error": "fetch failed: " + str(e)[:80]}

    phon = parse_phonetics(page)
    defs = parse_definitions(page)
    primary_pos = defs[0]["pos"] if defs else ""
    forms = parse_forms(page, primary_pos)
    examples = parse_examples(page)

    form_values = {f["value"].lower() for g in forms for f in g["items"]}
    candidates = parse_cognate_candidates(page, word, form_values)
    family = build_family(candidates, word)

    if not defs and not forms and not examples:
        return {"ok": False, "error": "word not found on Bing"}

    return {
        "ok": True,
        "word": word,
        "phonetic_us": phon["phonetic_us"],
        "phonetic_uk": phon["phonetic_uk"],
        "audio_us": phon["audio_us"],
        "audio_uk": phon["audio_uk"],
        "definitions": defs,
        "forms": forms,
        "examples": examples,
        "family": family,
        "tip": "",
        "source": "bing",
    }


# ---------------- HTTP 服务 ----------------
class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/ping":
            self._send(200, {"ok": True, "service": "bing-proxy", "version": 1})
            return
        if parsed.path == "/api/dict":
            qs = urllib.parse.parse_qs(parsed.query)
            word = (qs.get("word") or [""])[0]
            try:
                self._send(200, query_word(word))
            except Exception as e:
                self._send(200, {"ok": False, "error": "server error: " + str(e)[:80]})
            return
        self._send(404, {"ok": False, "error": "not found"})

    def log_message(self, fmt, *args):
        # 静默日志，避免干扰
        pass


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print("=" * 52)
    print("  必应词典本地代理已启动")
    print("  地址: http://127.0.0.1:%d" % PORT)
    print("  现在可打开 index.html 使用（本窗口请保持开启）")
    print("  按 Ctrl+C 停止")
    print("=" * 52)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
        server.shutdown()


if __name__ == "__main__":
    main()
