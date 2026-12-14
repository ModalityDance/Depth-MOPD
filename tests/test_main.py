import json

import pytest

from evaluation.code import judge
from evaluation.grade import integer
from evaluation.protocol import TASKS, count, fingerprint, sampling, validate
from evaluation.summarize import summarize
from scripts.config import ROOT, SCALES
from verl.utils.layer_selector import LayerSelector


def test_selector():
    active = LayerSelector(range(1, 27), initial_layers=[24, 25, 26])
    assert active.select() == [24, 25, 26]
    active.update({f"actor/layerwise_opd_loss_slot_{i}": v for i, v in enumerate([1, 3, 2])})
    assert active.select() == [1, 25, 26]
    restored = LayerSelector(range(1, 27), initial_layers=[24, 25, 26])
    restored.load_state_dict(json.loads(json.dumps(active.state_dict())))
    assert restored.select() == active.select() == [2, 25, 26]
    assert LayerSelector(range(1, 35)).select() == [1, 2, 3]


def test_main_results():
    scores = json.loads((ROOT / "results/depth.json").read_text())
    for scale, expected in zip(SCALES, (91.79, 88.94, 89.86), strict=True):
        assert round(summarize(scale, scores[scale])["overall_recovery"], 2) == expected
        assert set(scores[scale]) == set(TASKS)
        assert count(scale, "lcb") == (167 if scale == "3b" else 279)
        assert sampling(scale, "ifeval")["n"] == (16 if scale == "1.5b" else 1)
    with pytest.raises(ValueError):
        summarize("7b", {"aimo": 10})


def test_artifact_integrity():
    row = {"prompt": "question"}
    output = {"sha256": fingerprint(row), "index": 0, "responses": ["x"]}
    validate([row], [output], 1)
    with pytest.raises(ValueError):
        validate([row], [output], 4)
    with pytest.raises(ValueError):
        validate([{"prompt": "other"}], [output], 1)


def test_grading(monkeypatch):
    from verl.utils.reward_score.sandbox_fusion import utils
    assert integer(r"Answer is \boxed{012}") == 12
    tests = {"inputs": ["1"], "outputs": ["2"]}
    monkeypatch.setattr(utils, "_process_single_case", lambda *args: (True, {}))
    assert judge("unused", "lcb", tests, "```python\nprint(2)\n```")
    assert not judge("unused", "codecontests", tests, "no program")
