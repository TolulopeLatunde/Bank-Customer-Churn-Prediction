import pytest
from evaluate import evaluate, synthetic

def test_metrics():
    r=evaluate(synthetic())
    assert r==evaluate(synthetic())
    assert sum(r[k] for k in ["tn","fp","fn","tp"])==r["test_rows"]
    assert r["scenario_cost"]==r["fp"]+5*r["fn"]
    assert 0<=r["average_precision"]<=1
    assert 0<=r["threshold"]<=1

def test_invalid_cost():
    with pytest.raises(ValueError):
        evaluate(synthetic(),0)
