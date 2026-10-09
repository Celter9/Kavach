"""Synthetic scam-ecosystem generator with planted ground truth.

Real cybercrime complaint data is not public, so we generate it. Each ring owns
caller numbers, UPI IDs and mule bank accounts; money flows
UPI -> mule account -> ring collector -> (sometimes) a broker shared by two rings.
Because the rings and brokers are planted, the network analysis can be scored
against known answers.

Run from the project root:  python -m kavach.network.generate
"""
from __future__ import annotations

import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "scam_network"

SCAM_TYPES = [
    "digital_arrest",
    "kyc_update",
    "relative_emergency",
    "job_offer",
    "electricity_bill",
    "customs_parcel",
    "investment_tip",
]
BANKS = ["okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "paytm", "ibl"]
FIRST = ["rahul", "amit", "sunil", "neha", "pooja", "vikram", "arjun", "sneha", "ravi", "kiran"]


def _phone(rng: random.Random, used: set) -> str:
    while True:
        n = f"+91{rng.choice('6789')}{rng.randint(0, 999_999_999):09d}"
        if n not in used:
            used.add(n)
            return n


def _upi(rng: random.Random, used: set) -> str:
    while True:
        u = f"{rng.choice(FIRST)}{rng.randint(100, 9999)}@{rng.choice(BANKS)}"
        if u not in used:
            used.add(u)
            return u


def _account(rng: random.Random, used: set) -> str:
    while True:
        a = f"AC{rng.randint(10**9, 10**10 - 1)}"
        if a not in used:
            used.add(a)
            return a


def generate(n_rings: int = 6, n_brokers: int = 2, seed: int = 42) -> dict:
    rng = random.Random(seed)
    used_phones, used_upis, used_accts = set(), set(), set()
    start = date(2026, 6, 1)

    rings, complaints, transactions = {}, [], []

    for r in range(n_rings):
        ring_id = f"ring_{r}"
        numbers = [_phone(rng, used_phones) for _ in range(rng.randint(4, 10))]
        upis = [_upi(rng, used_upis) for _ in range(rng.randint(2, 5))]
        mules = [_account(rng, used_accts) for _ in upis]
        collector = _account(rng, used_accts)
        scam_types = rng.sample(SCAM_TYPES, rng.randint(1, 2))
        clone_rate = rng.uniform(0.3, 0.9)

        rings[ring_id] = {
            "numbers": numbers,
            "upis": upis,
            "mule_accounts": mules,
            "collector": collector,
            "scam_types": scam_types,
        }

        for upi, mule in zip(upis, mules):
            transactions.append({"src": f"upi:{upi}", "dst": f"acct:{mule}", "kind": "upi_link"})
            transactions.append({"src": f"acct:{mule}", "dst": f"acct:{collector}", "kind": "transfer"})

        for _ in range(rng.randint(20, 40)):
            complaints.append(
                {
                    "complaint_id": f"C{len(complaints) + 1:05d}",
                    "date": (start + timedelta(days=rng.randint(0, 120))).isoformat(),
                    "caller_number": rng.choice(numbers),
                    "upi_id": rng.choice(upis),
                    "scam_type": rng.choice(scam_types),
                    "cloned_voice": int(rng.random() < clone_rate),
                    "amount_inr": rng.choice([5_000, 15_000, 25_000, 50_000, 1_00_000, 2_50_000]),
                    "_true_ring": ring_id,
                }
            )

    # brokers: shared cash-out accounts that each serve two rings
    brokers = []
    ring_ids = list(rings)
    for b in range(min(n_brokers, n_rings // 2)):
        broker = _account(rng, used_accts)
        a, c = ring_ids[2 * b], ring_ids[2 * b + 1]
        for rid in (a, c):
            transactions.append(
                {"src": f"acct:{rings[rid]['collector']}", "dst": f"acct:{broker}", "kind": "transfer"}
            )
        brokers.append({"account": broker, "serves": [a, c]})

    # noise 1: one-off reports about innocent people (mistaken or spiteful complaints)
    for _ in range(15):
        complaints.append(
            {
                "complaint_id": f"C{len(complaints) + 1:05d}",
                "date": (start + timedelta(days=rng.randint(0, 120))).isoformat(),
                "caller_number": _phone(rng, used_phones),
                "upi_id": _upi(rng, used_upis),
                "scam_type": rng.choice(SCAM_TYPES),
                "cloned_voice": 0,
                "amount_inr": rng.choice([5_000, 15_000]),
                "_true_ring": "none",
            }
        )

    # noise 2: ~3% of genuine complaints record a wrong UPI ID from another ring
    for c in complaints:
        if c["_true_ring"] != "none" and rng.random() < 0.03:
            other = rng.choice([r for r in ring_ids if r != c["_true_ring"]])
            c["upi_id"] = rng.choice(rings[other]["upis"])

    rng.shuffle(complaints)
    return {"rings": rings, "brokers": brokers, "complaints": complaints, "transactions": transactions}


def save(data: dict, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    public_cols = [k for k in data["complaints"][0] if not k.startswith("_")]

    with open(out_dir / "complaints.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=public_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(data["complaints"])

    with open(out_dir / "transactions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["src", "dst", "kind"])
        w.writeheader()
        w.writerows(data["transactions"])

    truth = {
        "rings": data["rings"],
        "brokers": data["brokers"],
        "complaint_rings": {c["complaint_id"]: c["_true_ring"] for c in data["complaints"]},
    }
    with open(out_dir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=2)


if __name__ == "__main__":
    data = generate()
    save(data)
    n_noise = sum(c["_true_ring"] == "none" for c in data["complaints"])
    print(f"{len(data['rings'])} rings, {len(data['brokers'])} brokers, "
          f"{len(data['complaints'])} complaints ({n_noise} noise), "
          f"{len(data['transactions'])} money links")
    print(f"Saved to {OUT_DIR}")
