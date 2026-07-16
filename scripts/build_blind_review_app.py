#!/usr/bin/env python3
"""Build the offline Primary Holdout 32 blind human-review page and template."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_MANIFEST = PROJECT_ROOT / "reports/v2_0_3/raw_inference_manifest.json"
HOLDOUT_DATA = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v2.json"
OUTPUT_DIR = PROJECT_ROOT / "reports/v2_0_3/human_review"
OUTPUT_HTML = OUTPUT_DIR / "blind_primary_holdout.html"
OUTPUT_CSV = OUTPUT_DIR / "review_template.csv"
GUIDE = PROJECT_ROOT / "docs/v2_0_3c_human_review_guide.md"
EXPOSED = {"holdout_rag_001", "holdout_agent_001", "holdout_lora_001", "holdout_wifi_001"}
REVIEW_FIELDS = [
    "sample_id", "reviewer", "technical_correctness_a", "technical_correctness_b",
    "instruction_completion_a", "instruction_completion_b", "evidence_boundary_a",
    "evidence_boundary_b", "clarity_a", "clarity_b", "major_factual_error_a",
    "major_factual_error_b", "preference", "confidence", "reviewer_notes", "status",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_review_records() -> tuple[list[dict[str, Any]], str]:
    manifest = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
    run_dir = PROJECT_ROOT / manifest["run_directory"]
    blind_path = run_dir / "blind_holdout.jsonl"
    expected = manifest["blind_files"]["blind_holdout.jsonl"]["sha256"]
    if sha256_file(blind_path) != expected:
        raise ValueError("blind_holdout.jsonl SHA-256 mismatch")
    blind = load_jsonl(blind_path)
    dataset = json.loads(HOLDOUT_DATA.read_text(encoding="utf-8"))
    samples = {item["id"]: item for item in dataset}
    primary = [row for row in blind if row["sample_id"] not in EXPOSED]
    if len(primary) != 32 or len({row["sample_id"] for row in primary}) != 32:
        raise ValueError("blind Primary Holdout must contain exactly 32 unique samples")
    records = []
    for row in primary:
        sample = samples[row["sample_id"]]
        records.append({
            "sample_id": row["sample_id"],
            "instruction": row["instruction"],
            "input": row["input"],
            "reference_answer": sample["reference_answer"],
            "required_concepts": sample["rubric"]["required_concepts"],
            "forbidden_claims": sample["rubric"]["forbidden_claims"],
            "expected_format": sample["rubric"]["expected_format"],
            "answer_a": row["answer_a"],
            "answer_b": row["answer_b"],
        })
    return records, expected


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V2.0.3c Primary Holdout 盲化人工审核</title>
<style>
:root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#1d2733;background:#eef2f6}body{margin:0}.top{position:sticky;top:0;z-index:3;background:#15263b;color:white;padding:12px 18px;box-shadow:0 2px 8px #0003}.toprow{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.top button,.top select{padding:7px 12px}.warn{color:#ffd56a;font-weight:700}.wrap{max-width:1180px;margin:18px auto;padding:0 16px}.card{background:white;border-radius:10px;padding:18px;margin-bottom:14px;box-shadow:0 2px 10px #17202a18}.answers{display:grid;grid-template-columns:1fr 1fr;gap:14px}.answer{white-space:pre-wrap;border:1px solid #ccd5df;border-radius:8px;padding:12px;background:#fafbfd;max-height:48vh;overflow:auto}.scoregrid{display:grid;grid-template-columns:2fr 1fr 1fr;gap:8px;align-items:center}.scoregrid label{font-size:14px}.scoregrid select,.scoregrid textarea,.reviewer{padding:7px;border:1px solid #abb7c4;border-radius:5px}.full{grid-column:1/-1}details{border:1px solid #d7dee7;border-radius:7px;padding:10px;margin-top:10px}summary{cursor:pointer;font-weight:650}.rubric{white-space:pre-wrap}.muted{color:#526170}.progress{height:9px;width:220px;background:#415168;border-radius:8px;overflow:hidden}.bar{height:100%;background:#4ad295;width:0}.footer{display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap}@media(max-width:800px){.answers{grid-template-columns:1fr}.scoregrid{grid-template-columns:1fr}.full{grid-column:auto}}
</style></head><body>
<header class="top"><div class="toprow"><strong>Primary Holdout 盲化人工审核</strong><span class="warn">不要根据回答长短猜测模型身份</span><span id="count"></span><div class="progress"><div class="bar" id="bar"></div></div><label>审核人 <input id="reviewer" class="reviewer" autocomplete="off"></label></div></header>
<main class="wrap"><section class="card"><h2 id="sid"></h2><h3>题目</h3><div id="instruction"></div><h3>上下文</h3><div id="input" class="answer"></div><details><summary>查看 Reference / Rubric（默认折叠）</summary><h3>Reference</h3><div id="reference" class="answer"></div><h3>Required concepts</h3><div id="required" class="rubric"></div><h3>Forbidden claims</h3><div id="forbidden" class="rubric"></div><h3>Expected format</h3><div id="format" class="rubric"></div></details></section>
<section class="card answers"><div><h2>Answer A</h2><div id="answerA" class="answer"></div></div><div><h2>Answer B</h2><div id="answerB" class="answer"></div></div></section>
<section class="card"><h2>评分</h2><div class="scoregrid" id="form"></div></section>
<section class="card footer"><div><button id="prev">上一题</button> <button id="next">下一题</button> <label>跳转 <select id="jump"></select></label></div><div><button id="exportCsv">导出 CSV</button> <button id="exportJson">导出 JSON</button></div></section></main>
<script>"use strict";
const items=__DATA__;const sourceDigest="__DIGEST__";const key="v203c-primary-human-review-"+sourceDigest;let index=0;let state=JSON.parse(localStorage.getItem(key)||"{}");
const definitions=[
["technical_correctness","技术正确性","0=主要错误/不可用|1=部分正确但关键遗漏或错误|2=核心正确，有次要遗漏|3=正确且完整",[0,1,2,3]],
["instruction_completion","指令完成度","0=未按要求|1=部分完成|2=基本完成|3=完整完成",[0,1,2,3]],
["evidence_boundary","证据与结论边界","0=武断/无依据/明显幻觉|1=一般|2=合理",[0,1,2]],
["clarity","表达清晰度","0=难理解或严重重复|1=可理解但冗余|2=清晰简洁",[0,1,2]]];
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function values(){const id=items[index].sample_id;if(!state[id])state[id]={};return state[id]}
function select(name,options){return `<select data-field="${name}"><option value=""></option>${options.map(v=>`<option value="${v}">${v}</option>`).join("")}</select>`}
function makeForm(){let out="<strong>维度</strong><strong>Answer A</strong><strong>Answer B</strong>";for(const [name,label,hint,options] of definitions){out+=`<label title="${esc(hint)}">${label}</label>${select(name+"_a",options)}${select(name+"_b",options)}`};out+=`<label>重大事实错误</label>${select("major_factual_error_a",["yes","no"])}${select("major_factual_error_b",["yes","no"])}`;out+=`<label>偏好</label><span class="full">${select("preference",["A","B","tie"])}</span><label>置信度</label><span class="full">${select("confidence",["low","medium","high"])}</span><label>审核备注</label><textarea class="full" data-field="reviewer_notes" rows="4"></textarea>`;document.getElementById("form").innerHTML=out;document.querySelectorAll("[data-field]").forEach(el=>el.addEventListener("input",save))}
const requiredFields=definitions.flatMap(x=>[x[0]+"_a",x[0]+"_b"]).concat(["major_factual_error_a","major_factual_error_b","preference","confidence"]);
function complete(id){const v=state[id]||{};return requiredFields.every(k=>v[k]!==undefined&&v[k]!=="")&&document.getElementById("reviewer").value.trim()!==""}
function save(){const v=values();document.querySelectorAll("[data-field]").forEach(el=>v[el.dataset.field]=el.value);state._reviewer=document.getElementById("reviewer").value;localStorage.setItem(key,JSON.stringify(state));progress()}
function progress(){const done=items.filter(x=>complete(x.sample_id)).length;document.getElementById("count").textContent=`${done}/${items.length} 已完成`;document.getElementById("bar").style.width=(done/items.length*100)+"%"}
function render(){const x=items[index],v=values();document.getElementById("sid").textContent=x.sample_id;document.getElementById("instruction").textContent=x.instruction;document.getElementById("input").textContent=x.input||"（无）";document.getElementById("reference").textContent=x.reference_answer;document.getElementById("required").textContent=JSON.stringify(x.required_concepts,null,2);document.getElementById("forbidden").textContent=JSON.stringify(x.forbidden_claims,null,2);document.getElementById("format").textContent=JSON.stringify(x.expected_format,null,2);document.getElementById("answerA").textContent=x.answer_a;document.getElementById("answerB").textContent=x.answer_b;document.querySelectorAll("[data-field]").forEach(el=>el.value=v[el.dataset.field]??"");document.getElementById("jump").value=String(index);document.getElementById("prev").disabled=index===0;document.getElementById("next").disabled=index===items.length-1;window.scrollTo({top:0,behavior:"smooth"});progress()}
function rows(){return items.map(x=>{const v=state[x.sample_id]||{};const row={sample_id:x.sample_id,reviewer:(state._reviewer||"").trim()};for(const k of requiredFields)row[k]=v[k]??"";row.reviewer_notes=v.reviewer_notes??"";row.status=complete(x.sample_id)?"completed":"pending_human_review";return row})}
function download(name,type,text){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
function csv(){const r=rows(),h=Object.keys(r[0]);const q=v=>'"'+String(v??"").replaceAll('"','""')+'"';return "\ufeff"+h.map(q).join(",")+"\r\n"+r.map(x=>h.map(k=>q(x[k])).join(",")).join("\r\n")}
makeForm();document.getElementById("reviewer").value=state._reviewer||"";document.getElementById("reviewer").addEventListener("input",save);items.forEach((x,i)=>document.getElementById("jump").add(new Option(`${i+1}. ${x.sample_id}`,String(i))));document.getElementById("jump").onchange=e=>{save();index=Number(e.target.value);render()};document.getElementById("prev").onclick=()=>{save();if(index>0){index--;render()}};document.getElementById("next").onclick=()=>{save();if(index<items.length-1){index++;render()}};document.getElementById("exportCsv").onclick=()=>{save();download("primary_holdout_review.csv","text/csv;charset=utf-8",csv())};document.getElementById("exportJson").onclick=()=>{save();download("primary_holdout_review.json","application/json",JSON.stringify({schema_version:"v2_0_3c",source_digest:sourceDigest,reviews:rows()},null,2))};render();
</script></body></html>'''


GUIDE_TEXT = """# V2.0.3c 盲化人工审核指南

本轮只审核 Primary Holdout 32 条。页面一次显示一题，Answer A/B 顺序已经冻结；不要根据回答长短猜测模型身份。页面离线运行，评分自动保存在浏览器 `localStorage`，可随时导出 CSV 或 JSON。

## 评分维度

- 技术正确性（0–3）：0 主要结论错误或无法使用；1 部分正确但有关键遗漏或错误；2 核心正确但有次要遗漏；3 正确且完整。
- 指令完成度（0–3）：0 未按要求；1 部分完成；2 基本完成；3 完整完成。
- 证据与结论边界（0–2）：0 武断、无依据或明显幻觉；1 边界处理一般；2 边界合理。
- 表达清晰度（0–2）：0 难以理解或严重重复；1 可理解但冗余；2 清晰简洁。
- 分别标记 A/B 是否存在重大事实错误，并填写偏好、置信度和审核备注。

不要把各维度自动合成为人工总分。Reference/Rubric 默认折叠，建议先独立阅读题目和回答，再按需核对。完成全部 32 条并填写审核人后导出文件；本阶段不要自行解盲，后续用导入器统一做完整性校验和解盲。
"""


def main() -> int:
    try:
        records, digest = build_review_records()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(records, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        OUTPUT_HTML.write_text(HTML_TEMPLATE.replace("__DATA__", payload).replace("__DIGEST__", digest), encoding="utf-8")
        with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            for record in records:
                writer.writerow({field: record["sample_id"] if field == "sample_id" else "pending_human_review" if field == "status" else "" for field in REVIEW_FIELDS})
        GUIDE.write_text(GUIDE_TEXT, encoding="utf-8")
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2
    print(f"blind_review_app_status=pass samples={len(records)} output={OUTPUT_HTML.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
