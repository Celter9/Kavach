"""Interactive scam-ring map (a standalone HTML page using vis-network).

  python -m kavach ring-map
"""
from __future__ import annotations

import json
from pathlib import Path

from kavach.network.analysis import ScamNetwork

PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46a5a5", "#f032e6", "#9a6324",
           "#808000", "#000075", "#aa6e28", "#469990"]
SHAPES = {"number": "dot", "upi": "diamond", "account": "square"}


def build_graph_json(net: ScamNetwork, broker_min_participation: float = 0.45) -> dict:
    ring_colour = {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(sorted(net.rings))}
    # a broker's money links split roughly evenly between rings (participation >= ~0.5)
    brokers = {n for n, p in net.bridge_accounts(top=20) if p >= broker_min_participation}
    nodes = []
    for n, data in net.graph.nodes(data=True):
        kind = data["kind"]
        cid = net.partition[n]
        is_broker = n in brokers
        nodes.append({
            "id": n,
            "label": n.split(":", 1)[1][-6:] if kind != "upi" else n.split(":", 1)[1].split("@")[0],
            "title": f"{kind}: {n.split(':', 1)[1]}\nreports: {net.reports.get(n, 0)}"
                     + (f"\nring {cid}" if cid in net.rings else "\nnot in a ring")
                     + ("\nBROKER: links several rings" if is_broker else ""),
            "shape": "star" if is_broker else SHAPES[kind],
            "color": "#111111" if is_broker else ring_colour.get(cid, "#bbbbbb"),
            "size": 26 if is_broker else 10 + min(20, 2 * net.reports.get(n, 0)),
        })
    edges = [{"from": u, "to": v, "value": d.get("weight", 1)} for u, v, d in net.graph.edges(data=True)]
    return {"nodes": nodes, "edges": edges}


def to_html(net: ScamNetwork) -> str:
    graph = build_graph_json(net)
    rings = net.ring_summary()
    rows = "".join(f"<tr><td>{r['ring']}</td><td>{r['numbers']}</td><td>{r['upi_ids']}</td>"
                   f"<td>{r['accounts']}</td><td>{r['reports']}</td></tr>" for r in rings)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Kavach scam-ring map</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
body{{font-family:Segoe UI,system-ui,sans-serif;margin:0;display:flex;height:100vh;color:#222}}
#map{{flex:1;border-right:1px solid #ddd}}
aside{{width:300px;padding:16px;overflow:auto;font-size:14px}}
table{{border-collapse:collapse;width:100%}} td,th{{border-bottom:1px solid #eee;padding:4px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
</style></head><body>
<div id="map"></div>
<aside>
<h3>Scam rings found: {len(rings)}</h3>
<p>Colours = rings found by community detection. Dots = phone numbers, diamonds = UPI IDs,
squares = bank accounts, black stars = broker accounts linking several rings. Bigger = more reports.
Hover a node for details; drag to explore.</p>
<table><tr><th>Ring</th><th>Numbers</th><th>UPI</th><th>Accounts</th><th>Reports</th></tr>{rows}</table>
</aside>
<script>
const data = {json.dumps(graph)};
new vis.Network(document.getElementById('map'),
  {{nodes: new vis.DataSet(data.nodes), edges: new vis.DataSet(data.edges)}},
  {{physics: {{stabilization: true, barnesHut: {{gravitationalConstant: -4000}}}},
    edges: {{color: '#cccccc', scaling: {{min: 1, max: 4}}}},
    interaction: {{hover: true}} }});
</script></body></html>"""


def save(net: ScamNetwork, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_html(net), encoding="utf-8")
    return path
