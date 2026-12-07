"""Public live commitments for the standalone, contract-authorized sibling-shuffled control."""
from collections import defaultdict
from copy import deepcopy
import random

import pytest

from agenticdd import cycle
from agenticdd.contract import seed_for, validate
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, IntegerProblem, example_data, specification


def benchmark(root, *, registered=True, native=False):
    contract = specification(terminal_utility=dict(kind='best_score', arm='nft', target=1000,
                                                    marginal_gain_threshold=0.01))
    if registered:
        contract["sibling_shuffle_benchmark"] = True
    if native:
        contract["comparison_arms"] = ["shuffled"]
    policy, task = IntegerPolicy(), IntegerProblem()
    view = cycle.create(root,contract,example_data(),task=task,policy=policy,development=True)
    for action, settings in (("baseline",{}),("fit",FIT),("capture",CAPTURE)):
        view = cycle.advance(root,action,settings,task=task,policy=policy,expected_revision=view["revision"])
    return contract, task, policy, view


def test_standalone_shuffle_uses_native_sibling_permutation_and_optimizer_inputs(tmp_path):
    choices = (("nft",True,False),("shuffled",False,True))
    observed = []
    for arm, registered, native in choices:
        root = tmp_path / arm
        c, task, policy, view = benchmark(root,registered=registered,native=native)
        settings = dict(SEARCH, iterations=1)
        if registered:
            settings["shuffle_labels"] = True
        result = cycle.advance(root,"search",settings,task=task,policy=policy,expected_revision=view["revision"])
        assert result["arms"][arm]["updates"] == 1
        evidence = cycle.evidence(root)
        assert evidence["history"][-1]["settings"] == settings
        rows = evidence["arms"][arm]["rows"]
        groups = defaultdict(list)
        for row in rows:
            groups[row["group"]].append(row)
        for group, members in groups.items():
            earned = [r["earned_label"] for r in members]
            expected = earned.copy()
            random.Random(seed_for(c,"shuffle",0,group)).shuffle(expected)
            assert [r["label"] for r in members] == expected
        assert any(row["earned_label"] != row["label"] for row in rows)
        fields = ("group","occurrence","raw","verified_score","earned_label","label")
        batch = policy.updates[-1][1]
        assert [tuple(row[k] for k in fields) for row in batch] == [tuple(row[k] for k in fields) for row in rows]
        observed.append([tuple(row[k] for k in fields) for row in batch])
    assert observed[0] == observed[1]


def test_label_intervention_requires_authorized_live_learning_before_spend(tmp_path):
    for registered, learn, mode, choice in ((False,True,"live",True),(True,False,"live",True),
                                             (True,True,"snapshot",True),(True,True,"live","shuffle")):
        root = tmp_path / f"{registered}-{learn}-{mode}-{choice}"
        c, task, policy, view = benchmark(root,registered=registered)
        settings = dict(SEARCH,iterations=1,learn=learn,shuffle_labels=choice)
        with pytest.raises(ValueError):
            cycle.advance(root,"search",settings,task=task,policy=policy,
                          expected_revision=view["revision"],mode=mode)
        assert cycle.inspect(root) == view


def test_label_benchmark_contract_requires_single_targeted_nft_arm():
    c = specification(terminal_utility=dict(kind='best_score',arm='nft',target=1000,marginal_gain_threshold=.01),
                      sibling_shuffle_benchmark=True)
    for changed in (dict(comparison_arms=["shuffled"]),dict(terminal_utility={}),
                    dict(sibling_shuffle_benchmark=1)):
        with pytest.raises(ValueError):
            validate(dict(deepcopy(c),**changed),IntegerProblem())
