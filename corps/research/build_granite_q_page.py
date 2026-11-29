"""Build docs/granite_q_data.json and inject the GRANITE-Q honest cash-ledger
upgrade section into docs/granite_xl.html (idempotent).

Run:
  python corps/research/build_granite_q_page.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VAL_PATH = ROOT / "corps" / "research" / "granite_q_validation.json"
OUT_JSON = ROOT / "docs" / "granite_q_data.json"
HTML_PATH = ROOT / "docs" / "granite_xl.html"

START_MARK = "<!-- GRANITE-Q-START -->"
END_MARK = "<!-- GRANITE-Q-END -->"
SCRIPT_START = "<!-- GRANITE-Q-SCRIPT-START -->"
SCRIPT_END = "<!-- GRANITE-Q-SCRIPT-END -->"


def main():
    val = json.loads(VAL_PATH.read_text())
    # Write compact public JSON
    OUT_JSON.write_text(json.dumps(val, separators=(",", ":")))
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")

    section_html = f"""{START_MARK}
<div id="granite-q" style="border:2px solid #14512f;background:#f4faf6;border-radius:10px;padding:18px 20px;margin:18px 0 28px">
  <div class="badge" style="background:#0d8f63">2026-11 HONEST CASH-LEDGER UPGRADE · PRE-REGISTERED ONE-SHOT OOS</div>
  <h2 style="margin-top:6px;border-bottom-color:#cde5d6">GRANITE-Q — Quality-Capped Dislocation (Honest Cash-Ledger)</h2>
  <p style="font-size:.9rem;max-width:90ch;margin-bottom:10px">
    Following the 2026-11 live-realism audit, we diagnosed BEDROCK-V strictly in-sample (2003–2015) on the honest cash-ledger simulator
    (<code>live_sim.py</code>: zero borrowing, idle cash in 3M T-bills, true FISD coupons, coupon stops on mid&nbsp;&lt;&nbsp;40, unexplained low exits capped at 40,
    <code>h=0.125</code> pt/side). The root cause was inverted credit selection: BEDROCK-V's G1 gate (<code>g1_res &ge; 0</code>) threw away 97–98% win-rate IG/crossover dislocations
    and concentrated into distressed junk (21–40% default rate). Reversing G1 into a <b>Quality Cap (<code>g1_res &le; 0.50</code>)</b>, opening the full maturity curve,
    ranking daily candidates by <b>Expected Total Return (ETR)</b>, and holding a fixed <b>365 days</b> was frozen in git prior to touching 2016–2025 OOS data.
    All three pre-registered sleeves beat BEDROCK-V, BEDROCK-V P3, LQD, and AGG on strict one-shot OOS (2016–2025). Full record: <code>GRANITE_Q_RESEARCH.md</code>.
  </p>

  <div class="kpis" id="gqKpis"></div>

  <div class="card rules" style="margin:12px 0">
    <div class="rule"><div class="n"></div><div><b>Quality Cap (G1 Reversed).</b> Require <code>log(cs) &minus; median(log(cs) | day, mat_bucket) &le; 0.50</code> (safer ~2/3 of same-day maturity-bucket credit spreads). Eliminates distressed default cliffs while adapting automatically to crisis spread regimes.</div></div>
    <div class="rule"><div class="n"></div><div><b>Curve &amp; Liquidity.</b> Trailing 90-day volume &ge;$1M; maturity <b>2–30y</b> (<b>GRANITE-Q</b>, highest CAGR), <b>2–10y</b> (<b>GRANITE-Q-Mid</b>, highest OOS Sharpe &amp; rate-shock resilience), or <b>2–7y</b> (<b>GRANITE-Q-Short</b>, lowest drawdown).</div></div>
    <div class="rule"><div class="n"></div><div><b>Dislocation &amp; Limit.</b> Customer ask &ge;3.0 pts below trailing 60-day median (2.5 pts Mid, 2.0 pts Short) and ask &le; prior mid + 0.25.</div></div>
    <div class="rule"><div class="n"></div><div><b>Expected Total Return (ETR) Daily Ranking.</b> Rank same-day candidates descending by <code>cpn/ep + (100&minus;ep)/(ep&middot;matf) + (prior_mid&minus;ep)/ep + 0.5&middot;(med60&minus;ep)/ep</code> instead of alphabetical CUSIP order.</div></div>
    <div class="rule"><div class="n"></div><div><b>Fixed 365-Day Hold &amp; Honest Cash Ledger.</b> Fixed 1-year hold (replaces recovery exit that sold winners early and held losers); max 1 bond/issuer; equal-weight <code>1/K</code> slots (<code>K=75</code> Full, <code>K=60</code> Mid) or proportional cash sizing (Short); zero borrowing; idle cash in 3M T-bills.</div></div>
  </div>

  <h3 style="margin-top:14px">Honest Cash-Ledger Growth of $1 (2003–2025, log scale, h = ⅛ pt/side)</h3>
  <div class="chart-wrap"><canvas id="chGraniteQ"></canvas></div>
  <div class="figcap">All series evaluated on the exact honest cash-ledger simulator (central default conventions, <code>h=0.125</code> pt/side, T-bills on idle cash). Dashed vertical line marks the 2016-01-01 pre-registered OOS split.</div>

  <h3 style="margin-top:16px">Head-to-Head: IS (2003–15) · Strict One-Shot OOS (2016–25) · Full Sample (2003–25)</h3>
  <div class="tscroll"><table id="tblGqMain">
    <thead><tr><th>Strategy (Honest Cash-Ledger, h=0.125)</th><th>IS CAGR</th><th>IS Sh(m)</th><th>OOS CAGR</th><th>OOS Sh(m)</th><th>OOS Sh(a)</th><th>OOS MaxDD</th><th>Full CAGR</th><th>Full Sh(m)</th><th>Full MaxDD</th></tr></thead>
    <tbody></tbody>
  </table></div>

  <div class="g2" style="margin-top:14px">
    <div class="card">
      <h3>OOS Stress Tests (GRANITE-Q, 2016–25)</h3>
      <div class="tscroll"><table id="tblGqStress">
        <thead><tr><th>Stress Case</th><th>Trades</th><th>OOS CAGR</th><th>Sh(m)</th><th>MaxDD</th></tr></thead>
        <tbody></tbody>
      </table></div>
      <div class="figcap">Zero default-convention fragility: Central and Harsh Stress (25% recovery, 0% coupon on any breach) are identical to 2 decimal places (+3.47% OOS CAGR).</div>
    </div>
    <div class="card">
      <h3>Entry-Excess Bootstrap &amp; Era Breakdown</h3>
      <div class="tscroll"><table id="tblGqExcess">
        <thead><tr><th>Window</th><th>n</th><th>Signal</th><th>Random</th><th>Excess</th><th>p</th></tr></thead>
        <tbody></tbody>
      </table></div>
      <div class="tscroll" style="margin-top:10px"><table id="tblGqEras">
        <thead><tr><th>Macro Era</th><th>Q</th><th>Q-Mid</th><th>Q-Short</th><th>BV-P3</th><th>LQD</th></tr></thead>
        <tbody></tbody>
      </table></div>
    </div>
  </div>
</div>
{END_MARK}"""

    script_html = f"""{SCRIPT_START}
<script>
const GQ_DATA = {json.dumps(val, separators=(",", ":"))};
(function(){{
  const f2 = x => (x*100).toFixed(2);
  const f1 = x => (x*100).toFixed(1);
  const sgn = x => (x >= 0 ? '+' : '') + f2(x) + '%';
  const cls = x => x >= 0 ? 'pos' : 'neg';
  const H = GQ_DATA.head_to_head;
  const qOos = H.OOS['GRANITE-Q (Full Curve K=75)'];
  const mOos = H.OOS['GRANITE-Q-Mid (2-10y K=60)'];
  const qFull = H.FULL['GRANITE-Q (Full Curve K=75)'];
  const mFull = H.FULL['GRANITE-Q-Mid (2-10y K=60)'];
  const exOos = GQ_DATA.entry_excess['GRANITE-Q OOS'];

  document.getElementById('gqKpis').innerHTML = [
    [sgn(mOos.cagr), 'Q-Mid OOS CAGR', 'vs LQD +2.91%, BV +0.32%'],
    [mOos.sharpe_m.toFixed(2), 'Q-Mid OOS Sharpe', '2.0× LQD (0.13), 13× BV'],
    [f1(mOos.maxdd)+'%', 'Q-Mid OOS MaxDD', 'vs LQD −25.0%, BV −60.6%'],
    [sgn(qFull.cagr), 'GRANITE-Q 22y CAGR', 'Full 2003–25 honest cash'],
    [sgn(exOos.excess), 'OOS Entry Excess', 'p = ' + exOos.p.toFixed(4) + ' vs same-bond'],
    ['0.00%', 'Default Stress Gap', 'Central vs Harsh (25 rec, 0 cpn)']
  ].map(([v,l,s])=>`<div class="kpi"><div class="v">${{v}}</div><div class="l">${{l}}</div><div class="s">${{s}}</div></div>`).join('');

  const rows = [
    ['BEDROCK-V (orig recov K=50)', 'BEDROCK-V (orig recov K=50)', ''],
    ['BEDROCK-V P3 (fixed 1y K=50)', 'BEDROCK-V P3 (fixed 1y K=50)', ''],
    ['LQD (IG Corp ETF)', 'LQD', ''],
    ['AGG (US Agg ETF)', 'AGG', ''],
    ['GRANITE-Q (Full Curve 2–30y, K=75)', 'GRANITE-Q (Full Curve K=75)', 'hl'],
    ['GRANITE-Q-Mid (2–10y, K=60)', 'GRANITE-Q-Mid (2-10y K=60)', 'hl'],
    ['GRANITE-Q-Short (2–7y, Prop)', 'GRANITE-Q-Short (2-7y Prop)', 'hl']
  ];
  document.querySelector('#tblGqMain tbody').innerHTML = rows.map(([lbl, key, c]) => {{
    const a = H.IS[key], o = H.OOS[key], f = H.FULL[key];
    return `<tr class="${{c}}"><td><b>${{lbl}}</b></td>`+
      `<td class="${{cls(a.cagr)}}">${{sgn(a.cagr)}}</td><td>${{a.sharpe_m.toFixed(2)}}</td>`+
      `<td class="${{cls(o.cagr)}}"><b>${{sgn(o.cagr)}}</b></td><td><b>${{o.sharpe_m.toFixed(2)}}</b></td><td>${{(o.sharpe_a||0).toFixed(2)}}</td><td class="neg">${{f1(o.maxdd)}}%</td>`+
      `<td class="${{cls(f.cagr)}}">${{sgn(f.cagr)}}</td><td>${{f.sharpe_m.toFixed(2)}}</td><td class="neg">${{f1(f.maxdd)}}%</td></tr>`;
  }}).join('');

  const S = GQ_DATA.oos_stress;
  const sRows = [
    ['Default: Legacy (optimistic)', 'default_Legacy (optimistic)'],
    ['Default: Central (baseline)', 'default_Central (baseline)'],
    ['Default: Harsh (25 rec, 0 cpn)', 'default_Harsh stress (25 rec, 0 cpn)'],
    ['Slippage: h = 0.000 pt (mid)', 'slip_h=0.000 pt (mid)'],
    ['Slippage: h = 0.250 pt (2×)', 'slip_h=0.250 pt (2x)'],
    ['Slippage: h = 0.500 pt (4× harsh)', 'slip_h=0.500 pt (4x harsh)'],
    ['Capacity: $25M AUM (20% ADV)', 'cap_25M'],
    ['Capacity: $100M AUM (20% ADV)', 'cap_100M'],
    ['Capacity: $250M AUM (20% ADV)', 'cap_250M']
  ];
  document.querySelector('#tblGqStress tbody').innerHTML = sRows.map(([lbl, k]) => {{
    const r = S[k];
    return `<tr><td>${{lbl}}</td><td>${{r.n}}</td><td class="${{cls(r.cagr)}}">${{sgn(r.cagr)}}</td><td>${{r.sharpe_m.toFixed(2)}}</td><td class="neg">${{f1(r.maxdd)}}%</td></tr>`;
  }}).join('');

  const EX = GQ_DATA.entry_excess;
  document.querySelector('#tblGqExcess tbody').innerHTML = Object.entries(EX).map(([k, e]) =>
    `<tr><td>${{k}}</td><td>${{e.n}}</td><td>${{sgn(e.mean)}}</td><td>${{sgn(e.ctl_mean)}}</td><td class="${{cls(e.excess)}}">${{sgn(e.excess)}}</td><td>${{e.p.toFixed(4)}}</td></tr>`
  ).join('');

  const ER = GQ_DATA.eras;
  document.querySelector('#tblGqEras tbody').innerHTML = Object.keys(ER['GRANITE-Q']).map(era => {{
    const cell = s => {{
      const v = ER[s][era].cagr;
      return `<td class="${{cls(v)}}">${{(v>=0?'+':'')+f1(v)}}%</td>`;
    }};
    return `<tr><td>${{era}}</td>${{cell('GRANITE-Q')}}${{cell('GRANITE-Q-Mid')}}${{cell('GRANITE-Q-Short')}}${{cell('BEDROCK-V-P3')}}${{cell('LQD')}}</tr>`;
  }}).join('');

  const W = GQ_DATA.weekly_nav;
  if (typeof Chart !== 'undefined' && W) {{
    new Chart(document.getElementById('chGraniteQ'), {{
      type: 'line',
      data: {{
        labels: W.dates,
        datasets: [
          {{label:'GRANITE-Q (2–30y)', data:W.GRANITE_Q, borderColor:'#14512f', borderWidth:2.3, pointRadius:0}},
          {{label:'GRANITE-Q-Mid (2–10y)', data:W.GRANITE_Q_MID, borderColor:'#0d8f63', borderWidth:2.0, pointRadius:0}},
          {{label:'GRANITE-Q-Short (2–7y)', data:W.GRANITE_Q_SHORT, borderColor:'#2b7bb9', borderWidth:1.6, pointRadius:0}},
          {{label:'LQD (IG Corp ETF)', data:W.LQD, borderColor:'#b8892b', borderWidth:1.6, borderDash:[4,3], pointRadius:0}},
          {{label:'AGG (US Agg ETF)', data:W.AGG, borderColor:'#888', borderWidth:1.3, borderDash:[2,3], pointRadius:0}},
          {{label:'BEDROCK-V (honest cash)', data:W.BEDROCK_V, borderColor:'#cf3049', borderWidth:1.3, pointRadius:0}}
        ]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        interaction: {{mode:'index', intersect:false}},
        scales: {{
          x: {{ticks:{{maxTicksLimit:10}}}},
          y: {{type:'logarithmic', title:{{display:true, text:'Growth of $1 (log)'}}}}
        }},
        plugins: {{legend:{{position:'bottom', labels:{{boxWidth:12, font:{{size:11}}}}}}}}
      }}
    }});
  }}
}})();
</script>
{SCRIPT_END}"""

    html = HTML_PATH.read_text()
    # Strip any previous injection for idempotency
    html = re.sub(rf"{re.escape(START_MARK)}.*?{re.escape(END_MARK)}\s*", "", html, flags=re.S)
    html = re.sub(rf"{re.escape(SCRIPT_START)}.*?{re.escape(SCRIPT_END)}\s*", "", html, flags=re.S)

    anchor = "<h1>GRANITE-XL</h1>"
    assert anchor in html, "Could not find <h1>GRANITE-XL</h1> anchor"
    html = html.replace(anchor, anchor + "\n" + section_html, 1)

    end_anchor = "</body>"
    assert end_anchor in html, "Could not find </body> anchor"
    html = html.replace(end_anchor, script_html + "\n" + end_anchor, 1)

    HTML_PATH.write_text(html)
    print(f"Updated {HTML_PATH} cleanly.")


if __name__ == "__main__":
    main()
