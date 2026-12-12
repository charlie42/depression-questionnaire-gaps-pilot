"""Make a one-key-per-answer page for hand-rating a random sample of 'part' coverage judgements.
The questionnaire name is hidden; PHQ-9 and HiTOP-SR judgements are shuffled together.

    python pipeline/make_rating_sheet.py RUN [CAUSE] [N_EACH]
    -> work/rating/partial_check[_CAUSE].html  (open in a browser; ratings download as a CSV at the end)

The 76 ratings in the README were drawn in two batches:
  - 25 per questionnaire from an earlier run that left out experiences attributed to life events
    (work/runs/old/claude_sonnet_low):  make_rating_sheet.py work/runs/old/claude_sonnet_low
  - 13 per questionnaire from life-event experiences only, after they were added:
    make_rating_sheet.py work/runs/sonnet_low life 13
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import read_jsonl  # noqa: E402

SEED = 7
run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "work/runs/sonnet_low")
CAUSES = sys.argv[2].split(",") if len(sys.argv) > 2 else None
N_EACH = int(sys.argv[3]) if len(sys.argv) > 3 else 25
TAG = "_" + "_".join(CAUSES) if CAUSES else ""
dep = pd.read_csv(ROOT / "work/depression_experiences.csv").set_index("n")
phq = dict(pd.read_csv(ROOT / "data/items/phq9.csv").values)
h = pd.read_csv(ROOT / "data/items/hitop_sr.csv")
hit = {f"HSR_{x:03d}": t for x, t in zip(h.HSR, h.Text)}

rows = []
for q, f, text in (("PHQ-9", "cov_phq9.jsonl", phq), ("HiTOP-SR", "cov_hitop.jsonl", hit)):
    c = pd.DataFrame(read_jsonl(run / f)).drop_duplicates("n")
    if CAUSES:
        c = c[c.n.map(dep.cause).isin(CAUSES)]
    for r in c[c.level == "part"].sample(N_EACH, random_state=SEED).itertuples():
        rows.append({"n": int(r.n), "q": q, "label": dep.at[r.n, "label"], "quote": dep.at[r.n, "quote"],
                     "items": [text[i] for i in r.items]})
rows = pd.DataFrame(rows).sample(frac=1, random_state=SEED).to_dict("records")

html = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Partial match check</title><style>
body{font-family:system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;color:#222}
#bar{height:6px;background:#eee;border-radius:3px}#fill{height:6px;background:#3a7;border-radius:3px;width:0}
.prog{color:#888;font-size:14px;margin:8px 0 28px}.lab{font-size:28px;font-weight:600;margin-bottom:8px}
.quote{color:#777;font-style:italic;margin-bottom:28px}.ih{color:#888;font-size:13px;text-transform:uppercase;letter-spacing:.05em}
.item{font-size:20px;margin:6px 0;padding:8px 12px;background:#f4f4f8;border-radius:6px}
.keys{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:32px}
.k{border:1px solid #ccc;border-radius:8px;padding:12px;cursor:pointer;background:#fff;text-align:left;font-size:15px}
.k:hover{background:#f0f7f2}.k b{display:inline-block;width:26px;height:26px;line-height:26px;text-align:center;
background:#222;color:#fff;border-radius:5px;margin-right:8px}.k small{display:block;color:#777;margin:4px 0 0 34px}
.hint{color:#999;font-size:13px;margin-top:18px}</style></head><body>
<div id="bar"><div id="fill"></div></div><div class="prog" id="prog"></div><div id="card"></div>
<script>
const ROWS=__ROWS__;
const OPTS=[["1","Basically full","the item really is about this experience"],
 ["2","One piece only","the item covers one part; another clear part is left out"],
 ["3","Loose","same general mood, but the item asks about something else"],
 ["4","No match","the item does not fit at all"]];
const KEY="partial_check_v1__TAG__";let ans=JSON.parse(localStorage.getItem(KEY)||"{}");
function idx(){return ROWS.findIndex(r=>!(r.n+r.q in ans))}
function save(){localStorage.setItem(KEY,JSON.stringify(ans))}
function download(){const lines=["n,questionnaire,label,rating"].concat(ROWS.filter(r=>r.n+r.q in ans).map(r=>
 [r.n,r.q,'"'+r.label.replace(/"/g,'""')+'"',ans[r.n+r.q]].join(",")));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\n")],{type:"text/csv"}));
 a.download="partial_check_ratings__TAG__.csv";a.click()}
let last=[];
function show(){const i=idx(),done=Object.keys(ans).length;
 document.getElementById("fill").style.width=(100*done/ROWS.length)+"%";
 document.getElementById("prog").textContent=done+" of "+ROWS.length+" done";
 const c=document.getElementById("card");
 if(i<0){c.innerHTML='<div class="lab">All done, thank you!</div><p>The results file <b>partial_check_ratings__TAG__.csv</b> is in your Downloads folder.</p><button class="k" onclick="download()">Download again</button>';download();return}
 const r=ROWS[i];
 c.innerHTML='<div class="lab">'+r.label+'</div><div class="quote">"'+r.quote+'"</div><div class="ih">Matched item'+(r.items.length>1?"s":"")+'</div>'+
  r.items.map(t=>'<div class="item">'+t+'</div>').join("")+
  '<div class="keys">'+OPTS.map(o=>'<button class="k" onclick="pick(\''+o[0]+'\')"><b>'+o[0]+'</b>'+o[1]+'<small>'+o[2]+'</small></button>').join("")+'</div>'+
  '<div class="hint">Two items shown? Rate the one that fits best and ignore the other. Press 1–4 on the keyboard. Z = undo. Your answers are saved if you close the page.</div>'}
function pick(k){const r=ROWS[idx()];if(!r)return;ans[r.n+r.q]=k;last.push(r.n+r.q);save();show()}
document.addEventListener("keydown",e=>{if("1234".includes(e.key)&&e.key.length==1)pick(e.key);
 if(e.key=="z"||e.key=="Backspace"){const k=last.pop();if(k){delete ans[k];save();show()}}});
show();
</script></body></html>"""
out = ROOT / f"work/rating/partial_check{TAG}.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html.replace("__ROWS__", json.dumps(rows, ensure_ascii=False)).replace("__TAG__", TAG))
print(f"{len(rows)} rows -> {out}")
