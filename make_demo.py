"""Build the portable, offline results viewer from aggregate benchmark output."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
metrics = json.loads((root/"results/metrics.json").read_text())
data = json.dumps(metrics["policies"], allow_nan=False)
html = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scania APS Failure Alerts</title>
<style>
body{font:17px/1.6 system-ui,sans-serif;color:#172338;background:#f1f5fb;margin:0}
main{max-width:760px;padding:1.5rem;margin:auto}
section{background:white;border-radius:12px;border:1px solid #dce3ed;padding:1.25rem}
label,select{display:block}select{max-width:100%;font:inherit;padding:.4em}
dl{display:grid;grid-template-columns:1fr 1fr;gap:.4rem 1rem}
dt,dd{margin:0}dd{font-weight:700}
small{font-size:.88rem}
</style>
<main>
<h1>Scania APS Failure Alerts</h1>
<p>Compare two validation-selected alert policies on the same official test set of 16,000 operational records.</p>
<section aria-label="Held-out results">
<label for="policy">Model and policy</label><select id="policy"></select>
<dl id="numbers" aria-live="polite"></dl>
<small>The 2% target was applied to validation, not enforced on test. Challenge cost is a benchmark score, not money saved. No live scoring or maintenance decisions.</small>
</section>
</main>
<script>
const rows = __DATA__;
const menu = document.querySelector('#policy');
const stats = document.querySelector('#numbers');
const labels = {reference:'Reference',minimum_challenge_cost:'Lowest validation cost',validation_budget_2pct:'2% validation alert budget'};
rows.forEach((row, i) => menu.add(new Option(row.model + ': ' + labels[row.policy], i)));
function show(){
  const t=rows[Number(menu.value)].test;
  const values=[['Failures detected',t.detected+' of '+(t.detected+t.missed)],['Missed failures',t.missed],['False alerts',t.false_alerts],['Total alerts',t.alerts],['Alert rate',(100*t.alert_rate).toFixed(2)+'%'],['Challenge cost',t.challenge_cost.toLocaleString('en')]];
  stats.replaceChildren(...values.flatMap(([key,val])=>{
    const dt=document.createElement('dt');dt.textContent=key;
    const dd=document.createElement('dd');dd.textContent=val;return [dt,dd];
  }));
}
menu.value='3';menu.addEventListener('change',show);show();
</script>
"""
(root/"dashboard.html").write_text(html.replace("__DATA__",data),encoding="utf-8")
