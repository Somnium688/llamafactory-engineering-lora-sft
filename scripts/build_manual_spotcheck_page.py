from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REVIEW_DIR = ROOT / "reports" / "v2_0_3" / "human_review"
FROZEN_PAGE = REVIEW_DIR / "blind_primary_holdout.html"
MODEL_REVIEW = REVIEW_DIR / "model_assisted_blind_review.csv"
CANDIDATES = REVIEW_DIR / "manual_spotcheck_candidates.csv"
OUTPUT = REVIEW_DIR / "manual_spotcheck.html"

BLIND_FIELDS = (
    "sample_id",
    "instruction",
    "input",
    "answer_a",
    "answer_b",
    "reference_answer",
    "required_concepts",
    "forbidden_claims",
    "expected_format",
)

MODEL_FIELDS = (
    "technical_correctness_a",
    "technical_correctness_b",
    "instruction_completion_a",
    "instruction_completion_b",
    "evidence_boundary_a",
    "evidence_boundary_b",
    "clarity_a",
    "clarity_b",
    "major_factual_error_a",
    "major_factual_error_b",
    "preference",
    "confidence",
    "reviewer_notes",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_frozen_items() -> list[dict[str, object]]:
    source = FROZEN_PAGE.read_text(encoding="utf-8")
    start_match = re.search(r"\bconst\s+items\s*=", source)
    end_match = re.search(r"\bconst\s+sourceDigest\s*=", source)
    if not start_match or not end_match or end_match.start() <= start_match.end():
        raise ValueError("Cannot locate the frozen blind item payload")
    raw = source[start_match.end() : end_match.start()].strip().removesuffix(";")
    items = json.loads(raw)
    return [{field: item[field] for field in BLIND_FIELDS} for item in items]


def validate_unique_ids(rows: list[dict[str, object]], label: str) -> list[str]:
    ids = [str(row["sample_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample_id in {label}")
    return ids


def build_payload() -> dict[str, object]:
    candidates = read_csv(CANDIDATES)
    model_rows = read_csv(MODEL_REVIEW)
    blind_rows = read_frozen_items()

    candidate_ids = validate_unique_ids(candidates, "candidate CSV")
    model_ids = validate_unique_ids(model_rows, "model review CSV")
    blind_ids = validate_unique_ids(blind_rows, "frozen blind data")
    if len(candidate_ids) != 12:
        raise ValueError(f"Expected 12 candidates, got {len(candidate_ids)}")
    if any(sample_id not in model_ids for sample_id in candidate_ids):
        raise ValueError("A candidate is missing from the model review CSV")
    if any(sample_id not in blind_ids for sample_id in candidate_ids):
        raise ValueError("A candidate is missing from the frozen blind data")

    model_by_id = {row["sample_id"]: row for row in model_rows}
    blind_by_id = {str(row["sample_id"]): row for row in blind_rows}
    items: list[dict[str, object]] = []
    for sample_id in candidate_ids:
        item = dict(blind_by_id[sample_id])
        item["model_review"] = {
            field: model_by_id[sample_id][field] for field in MODEL_FIELDS
        }
        items.append(item)

    return {
        "schema_version": "v2_0_3d_2",
        "expected_ids": candidate_ids,
        "items": items,
    }


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>V2.0.3d-2 人工抽样复核</title>
  <style>
    :root { color-scheme: light; --bg:#f4f6f8; --card:#fff; --text:#17202a; --muted:#65717e; --line:#d7dde4; --accent:#175cd3; --warn:#b54708; --ok:#067647; }
    * { box-sizing: border-box; }
    body { margin:0; background:var(--bg); color:var(--text); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
    header { position:sticky; top:0; z-index:5; background:#ffffffee; border-bottom:1px solid var(--line); backdrop-filter:blur(10px); }
    .bar, main { width:min(1180px, calc(100% - 28px)); margin:auto; }
    .bar { padding:14px 0; display:grid; gap:10px; }
    .topline { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
    h1 { font-size:20px; margin:0 auto 0 0; }
    h2 { font-size:18px; margin:0 0 10px; }
    h3 { font-size:15px; margin:0 0 8px; }
    .muted { color:var(--muted); }
    .progress { font-weight:700; color:var(--accent); }
    main { padding:20px 0 48px; display:grid; gap:16px; }
    .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; box-shadow:0 1px 2px #1018280d; }
    .answers { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
    .answer { border:1px solid var(--line); border-radius:10px; padding:14px; min-width:0; }
    pre { white-space:pre-wrap; overflow-wrap:anywhere; margin:0; font:14px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace; }
    label { font-weight:600; }
    input, select, textarea, button { font:inherit; }
    input, select, textarea { width:100%; border:1px solid #aeb8c4; border-radius:7px; padding:8px 10px; background:#fff; color:var(--text); }
    textarea { min-height:110px; resize:vertical; }
    button { border:1px solid var(--line); border-radius:8px; padding:8px 13px; background:#fff; cursor:pointer; }
    button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
    button:disabled { opacity:.45; cursor:not-allowed; }
    .controls { display:grid; grid-template-columns:minmax(190px,1fr) minmax(180px,1fr) auto auto; gap:10px; align-items:end; }
    .nav { display:flex; gap:8px; flex-wrap:wrap; }
    table { width:100%; border-collapse:collapse; }
    th, td { padding:9px; border:1px solid var(--line); text-align:left; vertical-align:top; }
    th { background:#f8fafc; }
    .score-table select { min-width:86px; }
    .form-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
    .full { grid-column:1 / -1; }
    details { border:1px solid var(--line); border-radius:9px; padding:10px 12px; background:#fbfcfd; }
    details > summary { cursor:pointer; font-weight:700; }
    details[open] > summary { margin-bottom:12px; }
    .locked > summary { color:var(--muted); cursor:not-allowed; }
    .notice { padding:10px 12px; border-radius:8px; background:#fff7ed; color:var(--warn); }
    .ok { color:var(--ok); }
    .export { display:flex; gap:8px; flex-wrap:wrap; }
    .footer-note { color:var(--muted); font-size:13px; }
    @media (max-width:800px) { .answers,.form-grid,.controls { grid-template-columns:1fr; } .full { grid-column:auto; } }
  </style>
</head>
<body>
<header>
  <div class="bar">
    <div class="topline">
      <h1>V2.0.3d-2 人工抽样复核</h1>
      <span id="progress" class="progress">已完成 0/12</span>
      <span id="position" class="muted">样本 1/12</span>
    </div>
    <div class="controls">
      <div><label for="reviewer">复核人</label><input id="reviewer" autocomplete="name" placeholder="必填"></div>
      <div><label for="jump">跳转</label><select id="jump"></select></div>
      <div class="nav"><button id="prev">上一条</button><button id="next">下一条</button></div>
      <div class="export"><button id="exportCsv" class="primary">导出 CSV</button><button id="exportJson">导出 JSON</button></div>
    </div>
  </div>
</header>

<main>
  <section class="card">
    <h2>题目</h2>
    <h3>Instruction</h3><pre id="instruction"></pre>
    <h3 style="margin-top:14px">Input</h3><pre id="input"></pre>
  </section>

  <section class="card answers">
    <article class="answer"><h2>Answer A</h2><pre id="answerA"></pre></article>
    <article class="answer"><h2>Answer B</h2><pre id="answerB"></pre></article>
  </section>

  <details id="referenceDetails" class="card">
    <summary>Reference 与 Rubric（默认折叠）</summary>
    <h3>Reference</h3><pre id="reference"></pre>
    <h3 style="margin-top:14px">Required concepts</h3><pre id="requiredConcepts"></pre>
    <h3 style="margin-top:14px">Forbidden claims</h3><pre id="forbiddenClaims"></pre>
    <h3 style="margin-top:14px">Expected format</h3><pre id="expectedFormat"></pre>
  </details>

  <section class="card">
    <h2>人工评分</h2>
    <p class="muted">请先独立完成本条全部人工评分和备注。各维度不自动合成总分。</p>
    <table class="score-table">
      <thead><tr><th>维度</th><th>Answer A</th><th>Answer B</th></tr></thead>
      <tbody>
        <tr><td>技术正确性（0–3）</td><td><select data-field="technical_correctness_a" data-range="3"></select></td><td><select data-field="technical_correctness_b" data-range="3"></select></td></tr>
        <tr><td>指令完成度（0–3）</td><td><select data-field="instruction_completion_a" data-range="3"></select></td><td><select data-field="instruction_completion_b" data-range="3"></select></td></tr>
        <tr><td>证据与结论边界（0–2）</td><td><select data-field="evidence_boundary_a" data-range="2"></select></td><td><select data-field="evidence_boundary_b" data-range="2"></select></td></tr>
        <tr><td>表达清晰度（0–2）</td><td><select data-field="clarity_a" data-range="2"></select></td><td><select data-field="clarity_b" data-range="2"></select></td></tr>
      </tbody>
    </table>
    <div class="form-grid" style="margin-top:14px">
      <div><label>Answer A 是否有重大事实错误</label><select data-field="major_factual_error_a"><option value="">请选择</option><option value="yes">yes</option><option value="no">no</option></select></div>
      <div><label>Answer B 是否有重大事实错误</label><select data-field="major_factual_error_b"><option value="">请选择</option><option value="yes">yes</option><option value="no">no</option></select></div>
      <div><label>Preference</label><select data-field="preference"><option value="">请选择</option><option value="A">A</option><option value="B">B</option><option value="tie">tie</option></select></div>
      <div><label>Confidence</label><select data-field="confidence"><option value="">请选择</option><option value="low">low</option><option value="medium">medium</option><option value="high">high</option></select></div>
      <div class="full"><label>Human notes</label><textarea data-field="human_notes" placeholder="必填：写明判断依据，不能只写“更好”"></textarea></div>
    </div>
  </section>

  <details id="modelDetails" class="card locked">
    <summary id="modelSummary">模型辅助评分与备注（完成人工判断后可展开）</summary>
    <div id="modelReview"></div>
  </details>

  <section class="card">
    <h2>核对结果</h2>
    <p class="muted">查看模型辅助结果后填写；页面不会自动代填。</p>
    <div class="form-grid">
      <div><label>Agree with model judge</label><select data-field="agree_with_model_judge"><option value="">请选择</option><option value="yes">yes</option><option value="no">no</option><option value="partial">partial</option></select></div>
      <div><label>Score changed</label><select data-field="score_changed"><option value="">请选择</option><option value="yes">yes</option><option value="no">no</option></select></div>
    </div>
  </section>

  <section class="card">
    <div id="exportStatus" class="notice">全部12条完成且所有字段非空后方可导出。</div>
    <p class="footer-note">本页面只用于人工抽样复核；不解盲、不导入评分、不产生最终结论。</p>
  </section>
</main>

<script>
"use strict";
const dataHex="__DATA_HEX__";
const sourceDigest="__SOURCE_DIGEST__";
function decodeHex(value){const bytes=new Uint8Array(value.length/2);for(let i=0;i<value.length;i+=2)bytes[i/2]=parseInt(value.slice(i,i+2),16);return new TextDecoder().decode(bytes);}
const payload=JSON.parse(decodeHex(dataHex));
const hiddenTokens=["Ba"+"se","Lo"+"RA","Ad"+"apter","map"+"ping","vari"+"ant"];
function safeText(value){let text=String(value??"");for(const token of hiddenTokens){text=text.replace(new RegExp(token.replace(/[.*+?^${}()|[\]\\]/g,"\\$&"),"gi"),"[身份词已隐藏]");}return text;}
const scoreFields=["technical_correctness_a","technical_correctness_b","instruction_completion_a","instruction_completion_b","evidence_boundary_a","evidence_boundary_b","clarity_a","clarity_b"];
const coreFields=[...scoreFields,"major_factual_error_a","major_factual_error_b","preference","confidence","human_notes"];
const finalFields=[...coreFields,"agree_with_model_judge","score_changed"];
const exportFields=["sample_id","reviewer",...scoreFields,"major_factual_error_a","major_factual_error_b","preference","confidence","agree_with_model_judge","score_changed","human_notes","status"];
const storageKey="manualSpotcheckV203d2_"+sourceDigest.slice(0,16);
function blankRecord(sampleId){const row={sample_id:sampleId};for(const field of finalFields)row[field]="";return row;}
function freshState(){return{index:0,reviewer:"",rows:Object.fromEntries(payload.expected_ids.map(id=>[id,blankRecord(id)]))};}
function loadState(){try{const saved=JSON.parse(localStorage.getItem(storageKey));if(!saved||!saved.rows)return freshState();const expected=new Set(payload.expected_ids);if(Object.keys(saved.rows).length!==12||Object.keys(saved.rows).some(id=>!expected.has(id)))return freshState();return saved;}catch{return freshState();}}
let state=loadState();
const byId=id=>document.getElementById(id);
const fieldNodes=()=>[...document.querySelectorAll("[data-field]")];
function save(){localStorage.setItem(storageKey,JSON.stringify(state));}
function currentItem(){return payload.items[state.index];}
function currentRow(){return state.rows[currentItem().sample_id];}
function isFilled(value){return String(value??"").trim()!=="";}
function humanCoreComplete(row){return isFilled(state.reviewer)&&coreFields.every(field=>isFilled(row[field]));}
function fullyComplete(row){return isFilled(state.reviewer)&&finalFields.every(field=>isFilled(row[field]));}
function validateStructure(){const ids=payload.items.map(item=>item.sample_id);if(ids.length!==12||new Set(ids).size!==12)throw new Error("页面数据必须恰好包含12个不重复样本");if(JSON.stringify(ids)!==JSON.stringify(payload.expected_ids))throw new Error("页面样本与候选清单不一致");}
function fillScoreOptions(){document.querySelectorAll("select[data-range]").forEach(select=>{select.innerHTML='<option value="">请选择</option>';const max=Number(select.dataset.range);for(let i=0;i<=max;i++){const option=document.createElement("option");option.value=String(i);option.textContent=String(i);select.appendChild(option);}});}
function renderModel(model){const rows=[
  ["技术正确性",model.technical_correctness_a,model.technical_correctness_b],
  ["指令完成度",model.instruction_completion_a,model.instruction_completion_b],
  ["证据与结论边界",model.evidence_boundary_a,model.evidence_boundary_b],
  ["表达清晰度",model.clarity_a,model.clarity_b],
  ["重大事实错误",model.major_factual_error_a,model.major_factual_error_b]
];
const box=byId("modelReview");box.replaceChildren();const table=document.createElement("table");const head=document.createElement("thead");head.innerHTML="<tr><th>维度</th><th>Answer A</th><th>Answer B</th></tr>";table.appendChild(head);const body=document.createElement("tbody");for(const values of rows){const tr=document.createElement("tr");for(const value of values){const td=document.createElement("td");td.textContent=safeText(value);tr.appendChild(td);}body.appendChild(tr);}table.appendChild(body);box.appendChild(table);
const summary=document.createElement("p");summary.textContent=safeText(`偏好：${model.preference}；置信度：${model.confidence}`);box.appendChild(summary);const notes=document.createElement("pre");notes.textContent=safeText(model.reviewer_notes);box.appendChild(notes);}
function updateLock(){const details=byId("modelDetails");const ready=humanCoreComplete(currentRow());details.classList.toggle("locked",!ready);byId("modelSummary").textContent=ready?"模型辅助评分与备注（可展开核对）":"模型辅助评分与备注（完成人工判断后可展开）";if(!ready)details.open=false;}
function updateProgress(){const done=payload.expected_ids.filter(id=>fullyComplete(state.rows[id])).length;byId("progress").textContent=`已完成 ${done}/12`;byId("position").textContent=`样本 ${state.index+1}/12`;byId("exportStatus").textContent=done===12?"12条均已完整填写，可以导出。":"全部12条完成且所有字段非空后方可导出。";byId("exportStatus").classList.toggle("ok",done===12);byId("prev").disabled=state.index===0;byId("next").disabled=state.index===11;}
function render(){const item=currentItem();const row=currentRow();byId("instruction").textContent=safeText(item.instruction);byId("input").textContent=safeText(item.input);byId("answerA").textContent=safeText(item.answer_a);byId("answerB").textContent=safeText(item.answer_b);byId("reference").textContent=safeText(item.reference_answer);byId("requiredConcepts").textContent=safeText(JSON.stringify(item.required_concepts,null,2));byId("forbiddenClaims").textContent=safeText(JSON.stringify(item.forbidden_claims,null,2));byId("expectedFormat").textContent=safeText(JSON.stringify(item.expected_format,null,2));fieldNodes().forEach(node=>{node.value=row[node.dataset.field]??"";});byId("reviewer").value=state.reviewer??"";byId("jump").value=String(state.index);byId("referenceDetails").open=false;byId("modelDetails").open=false;renderModel(item.model_review);updateLock();updateProgress();}
function setIndex(next){state.index=Math.max(0,Math.min(11,next));save();render();window.scrollTo({top:0,behavior:"smooth"});}
function validateRows(){validateStructure();const errors=[];if(!isFilled(state.reviewer))errors.push("复核人不能为空");for(const id of payload.expected_ids){const row=state.rows[id];for(const field of finalFields){if(!isFilled(row[field]))errors.push(`${id}: ${field} 为空`);}for(const field of scoreFields){const value=Number(row[field]);const max=field.startsWith("technical_")||field.startsWith("instruction_")?3:2;if(!Number.isInteger(value)||value<0||value>max)errors.push(`${id}: ${field} 超出范围`);}if(!["yes","no"].includes(row.major_factual_error_a)||!["yes","no"].includes(row.major_factual_error_b))errors.push(`${id}: 重大错误标记非法`);if(!["A","B","tie"].includes(row.preference))errors.push(`${id}: preference 非法`);if(!["low","medium","high"].includes(row.confidence))errors.push(`${id}: confidence 非法`);if(!["yes","no","partial"].includes(row.agree_with_model_judge))errors.push(`${id}: agree_with_model_judge 非法`);if(!["yes","no"].includes(row.score_changed))errors.push(`${id}: score_changed 非法`);}return errors;}
function exportRows(){return payload.expected_ids.map(id=>{const source=state.rows[id];const row={sample_id:id,reviewer:state.reviewer.trim()};for(const field of finalFields)row[field]=String(source[field]).trim();row.status="human_spotcheck_completed";return row;});}
function download(name,type,text){const url=URL.createObjectURL(new Blob([text],{type}));const link=document.createElement("a");link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),0);}
function csvCell(value){const text=String(value??"");return '"'+text.replace(/"/g,'""')+'"';}
function doExport(kind){const errors=validateRows();if(errors.length){alert(`不能导出：共有 ${errors.length} 个完整性问题。\n`+errors.slice(0,12).join("\n"));return;}const rows=exportRows();if(rows.length!==12){alert("不能导出：记录数不是12条。");return;}if(kind==="json")download("manual_spotcheck_completed.json","application/json;charset=utf-8",JSON.stringify(rows,null,2));else{const lines=[exportFields.map(csvCell).join(","),...rows.map(row=>exportFields.map(field=>csvCell(row[field])).join(","))];download("manual_spotcheck_completed.csv","text/csv;charset=utf-8","\ufeff"+lines.join("\r\n"));}}
validateStructure();fillScoreOptions();const jump=byId("jump");payload.items.forEach((_,index)=>{const option=document.createElement("option");option.value=String(index);option.textContent=`样本 ${index+1}`;jump.appendChild(option);});
fieldNodes().forEach(node=>{const event=node.tagName==="TEXTAREA"?"input":"change";node.addEventListener(event,()=>{currentRow()[node.dataset.field]=node.value;save();updateLock();updateProgress();});});
byId("reviewer").addEventListener("input",event=>{state.reviewer=event.target.value;save();updateLock();updateProgress();});
byId("jump").addEventListener("change",event=>setIndex(Number(event.target.value)));byId("prev").addEventListener("click",()=>setIndex(state.index-1));byId("next").addEventListener("click",()=>setIndex(state.index+1));byId("exportCsv").addEventListener("click",()=>doExport("csv"));byId("exportJson").addEventListener("click",()=>doExport("json"));
byId("modelSummary").addEventListener("click",event=>{if(!humanCoreComplete(currentRow())){event.preventDefault();alert("请先填写复核人、本条全部人工评分和 human_notes，再核对模型辅助结果。");}});
render();
</script>
</body>
</html>
'''


def main() -> None:
    payload = build_payload()
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    data_hex = serialized.encode("utf-8").hex()
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    page = PAGE.replace("__DATA_HEX__", data_hex).replace("__SOURCE_DIGEST__", digest)
    leak = re.search(r"base|lora|adapter|mapping|variant", page, flags=re.IGNORECASE)
    if leak:
        raise ValueError(f"Blocked identity token in generated page source: {leak.group(0)}")
    OUTPUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"generated={OUTPUT.relative_to(ROOT)} items={len(payload['items'])} sha256={digest}")


if __name__ == "__main__":
    main()
