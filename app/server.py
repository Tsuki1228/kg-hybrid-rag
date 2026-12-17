"""HybridKGQA 前端 + 后台演示服务（仅依赖标准库，开箱即用）.

启动::

    python app/server.py --data data/MetaQA --port 7860

浏览器打开 http://127.0.0.1:7860 ，输入带 [实体] 标注的问题即可看到：
答案集合、置信度、拒答标记、候选路径模式（含概率/对比间隔/来源模块）与三元组证据。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from kgrag.cli import build_system  # noqa: E402
from kgrag.data import parse_question_line  # noqa: E402

STATE = {}

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>HybridKGQA · 知识图谱多跳推理演示</title>
<style>
:root{--bg:#f6f7fb;--card:#ffffff;--ink:#1f2430;--muted:#6b7280;--line:#e5e7eb;
--brand:#2563eb;--brand2:#7c3aed;--ok:#059669;--warn:#d97706;--bad:#dc2626;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
header{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;margin-bottom:18px}
h1{font-size:24px;margin:0;letter-spacing:.5px}
.sub{color:var(--muted);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:16px;box-shadow:0 1px 2px rgba(16,24,40,.04)}
label{font-size:13px;color:var(--muted);display:block;margin-bottom:6px}
textarea{width:100%;min-height:74px;border:1px solid var(--line);border-radius:10px;padding:12px;font-size:15px;resize:vertical;font-family:inherit}
.row{display:flex;gap:14px;align-items:flex-end;flex-wrap:wrap;margin-top:12px}
select,input[type=number]{border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:14px;background:#fff}
button{background:linear-gradient(135deg,var(--brand),var(--brand2));color:#fff;border:0;border-radius:10px;padding:10px 22px;font-size:15px;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}
.examples{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.ex{font-size:12px;color:var(--brand);background:#eef2ff;border-radius:999px;padding:4px 10px;cursor:pointer;border:1px solid #e0e7ff}
.answer{font-size:18px;font-weight:600;line-height:1.7}
.chip{display:inline-block;background:#eef2ff;color:#1e3a8a;border-radius:8px;padding:3px 9px;margin:3px 4px 3px 0;font-size:14px;font-weight:500}
.badge{display:inline-block;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;margin-left:8px;vertical-align:middle}
.b-ok{background:#dcfce7;color:var(--ok)} .b-warn{background:#fef3c7;color:var(--warn)} .b-bad{background:#fee2e2;color:var(--bad)}
.bar{height:8px;background:#eef0f4;border-radius:999px;overflow:hidden;width:220px;display:inline-block;vertical-align:middle;margin:0 8px}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,var(--brand),var(--brand2))}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{padding:9px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px}
.pill{display:inline-block;font-size:11px;border-radius:6px;padding:1px 6px;margin-right:4px;background:#f1f5f9;color:#334155}
.src{background:#e0f2fe;color:#0369a1}
.ev{font-family:Consolas,monospace;font-size:12.5px;color:#334155;background:#f8fafc;border-radius:6px;padding:2px 6px;display:inline-block;margin:2px 4px 2px 0}
.muted{color:var(--muted);font-size:13px}
h3{margin:0 0 10px;font-size:15px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.hide{display:none}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>HybridKGQA</h1>
    <span class="sub">A*/MCTS + 遗传算法 + 大模型语义引导 · 知识图谱多跳推理与幻觉抑制演示</span>
  </header>

  <div class="card">
    <label for="q">问题（用 <b>[实体]</b> 标出主题实体）</label>
    <textarea id="q">who directed the movies starred by [John Krasinski]</textarea>
    <div class="row">
      <div><label>跳数</label>
        <select id="hops"><option value="2" selected>2-hop</option><option value="3">3-hop</option><option value="1">1-hop</option></select>
      </div>
      <div><label>搜索预算（单元）</label>
        <select id="budget"><option>60</option><option selected>120</option><option>240</option></select>
      </div>
      <button id="go">开始推理</button>
      <span class="muted" id="status"></span>
    </div>
    <div class="examples">
      <span class="ex">what are the genres of the films directed by [Jerry Lewis]</span>
      <span class="ex">the films that share actors with the film [Creepshow] were in which languages</span>
      <span class="ex">who wrote the films directed by the director of [Ten]</span>
    </div>
  </div>

  <div id="out" class="hide">
    <div class="card">
      <h3>推理结果</h3>
      <div id="answer" class="answer"></div>
      <div class="muted" style="margin-top:8px" id="meta"></div>
    </div>
    <div class="card">
      <h3>候选路径模式（Top-5）</h3>
      <table>
        <thead><tr><th>#</th><th>关系序列</th><th>校准概率</th><th>重排分</th><th>对比间隔</th><th>来源</th><th>路径数</th><th>示例证据（三元组）</th></tr></thead>
        <tbody id="cands"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
document.querySelectorAll('.ex').forEach(e => e.onclick = () => { $('q').value = e.textContent; });
function render(d){
  if(d.error){ $('status').textContent = d.error; return; }
  $('out').classList.remove('hide');
  $('status').textContent = '';
  const conf = d.confidence;
  const cls = d.abstained ? 'b-bad' : (conf >= .9 ? 'b-ok' : (conf >= .7 ? 'b-warn' : 'b-bad'));
  const txt = d.abstained ? '证据不足，拒绝作答' : '已回答';
  $('answer').innerHTML = (d.abstained ? '<span class="muted">（无高置信路径，系统选择拒答）</span>' :
      d.answers.slice(0,24).map(a => `<span class="chip">${a}</span>`).join('') + (d.answers.length>24?`<span class="muted"> 等 ${d.answers.length} 个</span>`:''))
      + `<span class="badge ${cls}">${txt}</span>`;
  $('meta').innerHTML = `置信度 <span class="bar"><i style="width:${Math.round(conf*100)}%"></i></span> <b>${conf.toFixed(3)}</b>
      &nbsp;·&nbsp; 预期答案类型：${d.expected_type} &nbsp;·&nbsp; 搜索单元消耗：${d.expansions}
      &nbsp;·&nbsp; 答案数：${d.answers.length}`;
  $('cands').innerHTML = d.candidates.map((c,i) => `<tr>
      <td>${i+1}</td><td><b>${c.relseq.join(' → ')}</b></td>
      <td>${c.prob.toFixed(3)}</td><td>${c.score.toFixed(3)}</td><td>${c.margin>=0?'+':''}${c.margin.toFixed(3)}</td>
      <td>${c.sources.map(s=>`<span class="pill src">${s}</span>`).join('')}</td>
      <td>${c.n_paths} / ${c.n_endpoints}</td>
      <td>${c.evidence.map(e=>`<span class="ev">${e}</span>`).join('')}</td></tr>`).join('');
}
async function run(){
  const q = $('q').value.trim();
  if(!q) return;
  $('go').disabled = true; $('status').textContent = '推理中…';
  try{
    const r = await fetch('/api/query', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({question:q, hops:+$('hops').value, budget:+$('budget').value})});
    render(await r.json());
  }catch(e){ $('status').textContent = '请求失败：' + e; }
  finally{ $('go').disabled = false; }
}
$('go').onclick = run;
$('q').addEventListener('keydown', e => { if(e.key === 'Enter' && (e.ctrlKey||e.metaKey)) run(); });
// 服务端预渲染结果（用于静态快照/截图），或 URL 参数自动运行
if(window.__RESULT__){ render(window.__RESULT__); }
else { const _p = new URLSearchParams(location.search);
  if(_p.get('q')){ $('q').value = _p.get('q'); if(_p.get('hops')) $('hops').value = _p.get('hops'); if(_p.get('budget')) $('budget').value = _p.get('budget'); run(); } }
</script>
</body>
</html>
"""


def query(question: str, hops: int, budget: int) -> dict:
    kg, guide, qa = STATE["kg"], STATE["guide"], STATE["qa"]
    item = parse_question_line(question.strip() + "\t", 0, hops)
    if item is None:
        return {"error": "请在问题中用 [实体] 标出主题实体"}
    if kg.entity_id(item.topic) is None:
        return {"error": f"知识图谱中不存在实体：{item.topic}"}
    res = qa.answer(item, method="hybrid", budget=budget, top_show=5)
    cands = []
    for c in res.candidates:
        cands.append({
            "relseq": c["relseq"], "prob": c["prob"], "score": c["score"], "margin": c["margin"],
            "sources": c["sources"], "n_paths": c["n_paths"], "n_endpoints": c["n_endpoints"],
            "evidence": qa.evidence(c),
        })
    return {"question": res.question, "expected_type": res.expected_type, "answers": res.answers,
            "confidence": res.confidence, "abstained": res.abstained, "expansions": res.expansions,
            "candidates": cands}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            html = INDEX_HTML
            qs = parse_qs(u.query)
            if qs.get("q"):
                try:
                    res = query(qs["q"][0], int(qs.get("hops", ["2"])[0]), int(qs.get("budget", ["120"])[0]))
                except Exception as exc:
                    res = {"error": f"服务端异常：{exc}"}
                payload = json.dumps(res, ensure_ascii=False).replace("</", "<\\/")
                html = html.replace("</body>", f"<script>window.__RESULT__={payload};</script></body>")
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/query":
            self._send(404, b"not found", "text/plain")
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            out = query(payload.get("question", ""), int(payload.get("hops", 2)), int(payload.get("budget", 120)))
        except Exception as exc:  # pragma: no cover
            out = {"error": f"服务端异常：{exc}"}
        self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def log_message(self, *args):  # 静默日志
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "MetaQA"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--calibrator", default=os.path.join(ROOT, "results", "calibrator.json"))
    args = ap.parse_args()
    print("加载知识图谱与语义引导器 …")
    kg, guide, qa = build_system(args.data, args.calibrator)
    STATE.update(kg=kg, guide=guide, qa=qa)
    print(f"就绪：{kg.stats()}，访问 http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
