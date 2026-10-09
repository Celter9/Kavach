from kavach.network.analysis import ScamNetwork, adjusted_rand_index, evaluate
from kavach.network.generate import generate


def _network_and_truth():
    data = generate(seed=7)
    truth = {"rings": data["rings"], "brokers": data["brokers"]}
    return ScamNetwork(data["complaints"], data["transactions"]), truth


def test_ari_perfect_and_relabelled():
    assert adjusted_rand_index(["a", "a", "b", "b"], [1, 1, 2, 2]) == 1.0
    assert adjusted_rand_index(["a", "a", "b", "b"], [2, 2, 1, 1]) == 1.0


def test_rings_recovered_on_another_seed():
    net, truth = _network_and_truth()
    result = evaluate(net, truth)
    assert result["ring_recovery_ari"] > 0.9


def test_network_risk():
    net, truth = _network_and_truth()
    ring_number = next(iter(truth["rings"].values()))["numbers"][0]
    score, reason = net.network_risk(number=ring_number)
    assert score >= 0.7 and "scam ring" in reason
    assert net.network_risk(number="+910000000000") == (0.0, "not linked to any reported scam")
