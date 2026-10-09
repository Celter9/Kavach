"""Scam-ring network analysis.

Nodes are phone numbers (num:), UPI IDs (upi:) and bank accounts (acct:).
Edges: a complaint links the caller number to the UPI ID it asked for;
transactions link UPI IDs to mule accounts and accounts to each other.

  - Louvain community detection  -> scam rings
  - betweenness centrality       -> key accounts on the most money paths
  - participation coefficient    -> accounts whose links span different rings (brokers)
  - network_risk()               -> risk boost for a new call's number / UPI ID

Run from the project root:  python -m kavach.network.analysis
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import community as community_louvain
import networkx as nx

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "scam_network"
MIN_RING_SIZE = 5


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def adjusted_rand_index(true: list, pred: list) -> float:
    pairs = Counter(zip(true, pred))
    sum_cells = sum(comb(n, 2) for n in pairs.values())
    sum_true = sum(comb(n, 2) for n in Counter(true).values())
    sum_pred = sum(comb(n, 2) for n in Counter(pred).values())
    expected = sum_true * sum_pred / comb(len(true), 2)
    max_index = (sum_true + sum_pred) / 2
    return (sum_cells - expected) / (max_index - expected)


class ScamNetwork:
    def __init__(self, complaints: list[dict], transactions: list[dict], seed: int = 42):
        self.graph = nx.Graph()
        self.reports = Counter()

        for c in complaints:
            num, upi = f"num:{c['caller_number']}", f"upi:{c['upi_id']}"
            self.graph.add_node(num, kind="number")
            self.graph.add_node(upi, kind="upi")
            self.reports[num] += 1
            self.reports[upi] += 1
            w = self.graph.get_edge_data(num, upi, {}).get("weight", 0)
            self.graph.add_edge(num, upi, weight=w + 1)

        for t in transactions:
            for n in (t["src"], t["dst"]):
                self.graph.add_node(n, kind="upi" if n.startswith("upi:") else "account")
            self.graph.add_edge(t["src"], t["dst"], weight=1)

        self.partition = community_louvain.best_partition(self.graph, weight="weight", random_state=seed)
        members = defaultdict(list)
        for node, cid in self.partition.items():
            members[cid].append(node)
        self.rings = {cid: nodes for cid, nodes in members.items() if len(nodes) >= MIN_RING_SIZE}
        self.betweenness = nx.betweenness_centrality(self.graph)

    @classmethod
    def from_dir(cls, data_dir: Path = DATA_DIR) -> "ScamNetwork":
        return cls(_read_csv(data_dir / "complaints.csv"), _read_csv(data_dir / "transactions.csv"))

    def ring_summary(self) -> list[dict]:
        rows = []
        for cid, nodes in self.rings.items():
            kinds = Counter(self.graph.nodes[n]["kind"] for n in nodes)
            rows.append(
                {
                    "ring": cid,
                    "numbers": kinds["number"],
                    "upi_ids": kinds["upi"],
                    "accounts": kinds["account"],
                    "reports": sum(self.reports[n] for n in nodes if n.startswith("num:")),
                }
            )
        return sorted(rows, key=lambda r: r["reports"], reverse=True)

    def key_accounts(self, top: int = 5) -> list[tuple[str, float]]:
        accts = [(n, b) for n, b in self.betweenness.items() if n.startswith("acct:")]
        return sorted(accts, key=lambda x: x[1], reverse=True)[:top]

    def participation(self, node: str) -> float:
        """Participation coefficient: 0 = all links inside one community, -> 1 = spread across many."""
        k = self.graph.degree(node)
        if k == 0:
            return 0.0
        per_comm = Counter(self.partition[nb] for nb in self.graph.neighbors(node))
        return 1 - sum((c / k) ** 2 for c in per_comm.values())

    def bridge_accounts(self, top: int = 5) -> list[tuple[str, float]]:
        """Accounts whose money links span different rings (likely brokers), ties broken by betweenness."""
        accts = [n for n in self.graph if n.startswith("acct:")]
        ranked = sorted(accts, key=lambda n: (self.participation(n), self.betweenness[n]), reverse=True)
        return [(n, round(self.participation(n), 3)) for n in ranked[:top]]

    def network_risk(self, number: str | None = None, upi: str | None = None) -> tuple[float, str]:
        """0-1 network risk for a new call, plus a plain-language reason."""
        best = (0.0, "not linked to any reported scam")
        for node in (f"num:{number}" if number else None, f"upi:{upi}" if upi else None):
            if node is None or node not in self.graph:
                continue
            label = "number" if node.startswith("num:") else "UPI ID"
            cid = self.partition[node]
            if cid in self.rings:
                ring_reports = sum(self.reports[n] for n in self.rings[cid] if n.startswith("num:"))
                score = round(min(1.0, 0.7 + 0.3 * ring_reports / 50), 2)
                reason = f"{label} belongs to a scam ring with {ring_reports} reports"
            else:
                score, reason = 0.3, f"{label} reported {self.reports[node]} time(s), not linked to a ring"
            if score > best[0]:
                best = (score, reason)
        return best


def evaluate(net: ScamNetwork, truth: dict) -> dict:
    true_ring = {}
    for rid, ring in truth["rings"].items():
        for n in ring["numbers"]:
            true_ring[f"num:{n}"] = rid
        for u in ring["upis"]:
            true_ring[f"upi:{u}"] = rid
        for a in ring["mule_accounts"] + [ring["collector"]]:
            true_ring[f"acct:{a}"] = rid

    nodes = [n for n in true_ring if n in net.partition]
    ari = adjusted_rand_index([true_ring[n] for n in nodes], [net.partition[n] for n in nodes])

    brokers = {f"acct:{b['account']}" for b in truth["brokers"]}
    top_k = len(brokers)
    by_betweenness = {n for n, _ in net.key_accounts(top=top_k)}
    by_participation = {n for n, _ in net.bridge_accounts(top=top_k)}
    return {
        "planted_rings": len(truth["rings"]),
        "detected_rings": len(net.rings),
        "ring_recovery_ari": round(ari, 3),
        f"brokers_in_top_{top_k}_by_betweenness": f"{len(brokers & by_betweenness)}/{len(brokers)}",
        f"brokers_in_top_{top_k}_by_participation": f"{len(brokers & by_participation)}/{len(brokers)}",
    }


if __name__ == "__main__":
    net = ScamNetwork.from_dir()
    truth = json.load(open(DATA_DIR / "ground_truth.json", encoding="utf-8"))

    print(f"Graph: {net.graph.number_of_nodes()} nodes, {net.graph.number_of_edges()} edges")
    print("\nDetected rings:")
    for r in net.ring_summary():
        print(f"  ring {r['ring']:>2}: {r['numbers']} numbers, {r['upi_ids']} UPI IDs, "
              f"{r['accounts']} accounts, {r['reports']} reports")

    broker_set = {f"acct:{b['account']}" for b in truth["brokers"]}
    print("\nKey accounts (highest betweenness):")
    for n, b in net.key_accounts():
        tag = "  <-- planted broker" if n in broker_set else ""
        print(f"  {n}  {b:.3f}{tag}")
    print("\nBridge accounts (highest participation coefficient):")
    for n, p in net.bridge_accounts():
        tag = "  <-- planted broker" if n in broker_set else ""
        print(f"  {n}  {p:.3f}{tag}")

    print("\nEvaluation against planted answers:")
    for k, v in evaluate(net, truth).items():
        print(f"  {k}: {v}")

    ring_number = truth["rings"]["ring_0"]["numbers"][0]
    print("\nNetwork risk examples:")
    print(f"  known ring number  -> {net.network_risk(number=ring_number)}")
    print(f"  unknown number     -> {net.network_risk(number='+919999999999')}")
