import pytest
CS = pytest.importorskip("ConfigSpace")
pytest.importorskip("smac")

from test_discovery_cycle import IntegerProblem, IntegerPolicy, specification, example_data, FIT, CAPTURE, SEARCH
from agenticdd import cycle


def registered(root):
    space = CS.ConfigurationSpace({"radius": (.01, .5)})
    c = specification(terminal_utility={"kind": "new_classes", "arm": "nft", "marginal_gain_threshold": .01},
                      research={"space": space.to_serialized_dict(), "horizon": 4,
                                "utility": "mean_score", "minimum_valid_fraction": 1.0,
                                "max_live_iterations": 2, "default_recipe": {"radius": .25}})
    task, policy = IntegerProblem(), IntegerPolicy()
    cycle.create(root, c, example_data(), task=task, policy=policy, development=True)
    def advance(stage, recipe, mode="live", **kwargs):
        return cycle.advance(root, stage, recipe, mode=mode, task=task, policy=policy,
                             expected_revision=cycle.inspect(root)["revision"], **kwargs)
    return advance


def test_frozen_trials_share_budget_and_preserve_archive(tmp_path):
    from agenticdd import development
    root = tmp_path / "run"
    advance = registered(root)
    f = {"expected_gain": 0, "rationale": "measure capture before search"}
    for stage, settings in [("baseline", {}), ("fit", FIT), ("capture", CAPTURE)]:
        advance(stage, settings, forecast=f)
    before = cycle.state(root)
    proposed = development.advice(root)
    after = advance("search", proposed["recipe"], "snapshot", forecast=f)
    s = cycle.state(root)
    event = s["history"][-1]
    assert event["context"]["contract_hash"] == s["contract_hash"]
    assert s["arms"] == before["arms"] and s["certificates"] == before["certificates"]
    assert after["spent"] - before["spent"] == event["charged"] > 0
    assert event["result"]["gate_pass"] and len(event["result"]["receipts"]) == 4
    assert len(event["decision"]["selected"]["recipe"]) == 1
    assert event["contract_version"] == "v1"
    assert development.advice(root)["observations"] == 1
    with pytest.raises(ValueError):
        advance("search", dict(SEARCH, iterations=3), forecast=f)
    advance("search", SEARCH, forecast=f)
    done = advance("stop", {"reason": "marginal_gain", "forecast_gain_per_cost": 0.0, "rationale": "diminishing returns"})
    assert done["stop_reason"]["reason"] == "marginal_gain"
    assert done["utility_trajectory"][-1]["utility"] == done["utility"]
    assert len(done["utility_trajectory"]) == 6


def test_space_change_filters_old_observations_and_preserves_receipts(tmp_path):
    from agenticdd import development
    root = tmp_path / "run"
    advance = registered(root)
    f = {"expected_gain": 1, "rationale": "prospective"}
    for stage, settings in [("baseline", {}), ("fit", FIT), ("capture", CAPTURE)]:
        advance(stage, settings, forecast=f)
    for x in [.12, .4]:
        advance("search", {"radius": x}, "snapshot", forecast=f)
    revision = cycle.inspect(root)["revision"]
    narrow = CS.ConfigurationSpace({"radius": (.1, .2)}).to_serialized_dict()
    assert development.set_space(root, narrow, revision)["compatible_observations"] == 1
    assert development.advice(root)["observations"] == 1
    with pytest.raises(ValueError):
        development.set_space(root, narrow, revision)
    with pytest.raises(ValueError):
        advance("search", {"radius": .45}, "snapshot", forecast=f)
    assert sum(e.get("mode") == "snapshot" for e in cycle.state(root)["history"]) == 2


def test_failed_capture_prevents_downstream_space_changes_and_stale_advice(tmp_path, monkeypatch):
    from agenticdd import development
    root = tmp_path / "run"
    advance = registered(root)
    forecast = {"expected_gain": 0, "rationale": "measure capture"}
    for stage, settings in [("baseline", {}), ("fit", FIT), ("capture", CAPTURE), ("search", SEARCH), ("refit", FIT)]:
        advance(stage, settings, forecast=forecast)
    sample = IntegerPolicy.sample
    monkeypatch.setattr(IntegerPolicy, "sample", lambda self, *args, **kwargs: sample(self, *args, **dict(kwargs, zero=True)))
    failed = advance("capture", CAPTURE, forecast=forecast)
    assert failed["phase"] in cycle.CLOSED_CAPTURE_PHASES and failed["development_context"]
    advice = cycle.suggest_refit(root, failed["revision"])
    with pytest.raises(ValueError):
        development.advice(root)
    with pytest.raises(ValueError):
        development.set_space(root, cycle.state(root)["contract"]["research"]["space"], failed["revision"])
    assert cycle.suggest_refit(root, failed["revision"]) == advice


def test_snapshot_interruption_reexecutes_original_reservation_once(tmp_path, monkeypatch):
    from agenticdd import development
    root = tmp_path / "restart"
    advance = registered(root)
    f = {"expected_gain": 0.1, "rationale": "one fixed development panel"}
    for stage, settings in [("baseline", {}), ("fit", FIT), ("capture", CAPTURE)]:
        advance(stage, settings, forecast=f)
    before = cycle.inspect(root)
    recipe = {"radius": 0.26}
    worker = development.FrozenParentStrategy.evaluate

    def interrupt(*args, **kwargs):
        worker(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(development.FrozenParentStrategy, "evaluate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        advance("search", recipe, "snapshot", forecast=f)
    interrupted = cycle.inspect(root)
    pending = interrupted["pending"]
    assert interrupted["spent"] == before["spent"] + pending["reserved"]
    assert pending["forecast"] == f
    assert pending["context"] == interrupted["development_context"]
    assert len(interrupted["utility_trajectory"]) == len(before["utility_trajectory"])
    monkeypatch.setattr(development.FrozenParentStrategy, "evaluate", worker)
    after = advance("recover", {})
    history = cycle.state(root)["history"]
    assert history[-1]["recovered"] and history[-1]["id"] == pending["id"]
    assert history[-1]["charged"] == after["spent"] - before["spent"]
    assert len(after["utility_trajectory"]) == len(before["utility_trajectory"]) + 1
    assert development.advice(root)["observations"] == 1
    with pytest.raises(ValueError):
        advance("recover", {})
    assert cycle.inspect(root) == after


def test_research_live_budget_stop_requires_legal_unaffordable_block(tmp_path):
    root = tmp_path / "budget"
    advance = registered(root)
    before = cycle.inspect(root)
    for reason in ({"reason":"budget"}, {"reason":"budget","next_stage":"fit","next_recipe":FIT},
                   {"reason":"budget","next_stage":"baseline","next_recipe":{}}):
        with pytest.raises(ValueError):
            advance("stop", reason)
    with pytest.raises(ValueError):
        advance("baseline", {})
    assert cycle.inspect(root) == before


def test_quote_enforces_the_same_live_recipe_space_as_commit(tmp_path):
    root = tmp_path / "quote"
    advance = registered(root)
    f = {"expected_gain": 0.1, "rationale": "checking proposal validity"}
    for stage, settings in [("baseline", {}), ("fit", FIT), ("capture", CAPTURE)]:
        advance(stage, settings, forecast=f)
    before = cycle.inspect(root)
    with pytest.raises(ValueError, match="development space"):
        cycle.preview(root, "search", dict(SEARCH, radius=.8), task=IntegerProblem(), policy=IntegerPolicy(),
                      expected_revision=before["revision"])
    assert before == cycle.inspect(root)


@pytest.mark.parametrize("cut", ["after_reservation", "after_settlement"])
def test_operator_recovers_bound_marvin_tool_from_either_journal_boundary(tmp_path, monkeypatch, capsys, cut):
    import json
    from agenticdd import cli
    from agenticdd.llm import host
    root = tmp_path / "host-recovery"
    registered(root)
    cli.attach(root, "fixture", None, 12)
    monkeypatch.setattr(cli, "_runtime", lambda path:(IntegerProblem(),IntegerPolicy()))
    session = root / "host"
    request = host.request_turn(session)
    args = {"action":"baseline", "expected_revision":0, "settings":{}, "mode":"live",
            "forecast":{"expected_gain":0,"rationale":"testing durable operator recovery"}}
    event = {"id":"paid-0","name":"advance_discovery","arguments":args}
    original = cycle._execute
    with monkeypatch.context() as m:
        if cut == "after_reservation":
            def die(*args, **kwargs):
                raise KeyboardInterrupt
            m.setattr(cycle, "_execute", die)
        def run(**arguments):
            cli.handlers(root)["advance_discovery"](**arguments)
            raise KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            host.submit_turn(session, request_id=request["request_id"],response={"content":"","tool_calls":[event]},
                             handlers={"advance_discovery":run})
    assert host.status(session)["status"] == "interrupted"
    assert original is cycle._execute
    before = cycle.inspect(root)
    cli.main(["recover",str(root),"--revision",str(before["revision"])])
    status = json.loads(capsys.readouterr().out)
    assert status["recovered"] and host.status(session)["status"] == "awaiting_model"
    rows = cycle.state(root)["history"]
    assert len(rows) == 1 and rows[0]["marvin_call"] == {"request_id":request["request_id"],"tool_call_id":"paid-0"}
    assert cycle.inspect(root)["spent"] == cycle.state(root)["setup_cost"] + rows[0]["charged"]
    msg = next(m for m in host.request_turn(session)["messages"] if m["role"] == "tool")
    recovered = json.loads(msg["content"])
    assert recovered["recorded_stage"]["id"] == rows[0]["id"]
    assert recovered["executed_again"] == (cut == "after_reservation")


def test_switch_to_suggested_sampler_requires_new_capture_and_preserves_trial_context(tmp_path):
    import copy
    from agenticdd import development
    root = tmp_path / "run"
    space = CS.ConfigurationSpace({"radius": (.1, .9), "sampler": ["midpoint", "pcfm"]})
    c = specification(terminal_utility={"kind": "new_classes", "arm": "nft", "marginal_gain_threshold": .01},
                      research={"space": space.to_serialized_dict(), "default_recipe":{"radius":.4,"sampler":"midpoint"},
                                "horizon":4,"utility":"mean_score","minimum_valid_fraction":1,"max_live_iterations":2})
    task, policy = IntegerProblem(), IntegerPolicy()
    cycle.create(root, c, example_data(), task=task, policy=policy, development=True)
    f = {"expected_gain":0,"rationale":"Test the alternate sampler through its own paid capture."}
    def advance(stage, recipe, mode="live"):
        return cycle.advance(root, stage, recipe, task=task, policy=policy, mode=mode,
                             expected_revision=cycle.inspect(root)["revision"], forecast=f)
    for stage, settings in [("baseline", {}),("fit", FIT),("capture", CAPTURE)]:
        advance(stage, settings)
    initial = copy.deepcopy(cycle.state(root)["development_context"])
    advance("search", {"radius":.4,"sampler":"pcfm"}, "snapshot")
    assert "capture" in cycle.inspect(root)["available_actions"]
    switched = advance("capture", {"sampler":"pcfm","steps":2})
    assert switched["phase"] == "search"
    assert cycle.state(root)["development_context"] == initial
    assert development.advice(root, {"radius":.4,"sampler":"pcfm"})["observations"] == 1
    advance("search", dict(SEARCH,radius=.4))
    assert cycle.state(root)["history"][-1]["decision"]["selected"]["recipe"]["sampler"] == "pcfm"


def test_marvin_cannot_finalize_active_campaign_without_stop_receipt(tmp_path, monkeypatch):
    import json
    from agenticdd import cli
    root = tmp_path / "run"
    advance = registered(root)
    monkeypatch.setattr(cli, "_runtime", lambda root: (IntegerProblem(),IntegerPolicy()))
    cli.attach(root, "external", None, 12)
    request = cli.session_command(root, "request")
    packet = tmp_path / "answer.json"
    packet.write_text(json.dumps({"request_id":request["request_id"],"response":{"content":"Research complete","tool_calls":[]}}))
    with pytest.raises(ValueError,match="stop"):
        cli.session_command(root,"respond",packet=packet)
    advance("stop", {"reason":"marginal_gain","forecast_gain_per_cost":0,"rationale":"End this qualification"})
    assert cli.session_command(root,"respond",packet=packet)["status"] == "completed"


def test_marvin_request_describes_exact_snapshot_call_for_preview_and_commit(tmp_path):
    from agenticdd import cli
    from agenticdd.llm import host

    root = tmp_path / "campaign"
    registered(root)
    cli.attach(root, "fixture", None, 12)
    public = host.request_turn(root / "host")
    assert '"mode": "snapshot", "settings": {"radius": 0.25}' in public["system"]
    tools = {item["name"]: item["input_schema"]["properties"] for item in public["tools"]}
    for name in ("advance_discovery", "preview_discovery"):
        assert "mode" in next(t for t in public["tools"] if t["name"] == name)["input_schema"]["required"]
        assert tools[name]["mode"]["default"] == "live"
        assert 'mode="snapshot"' in tools[name]["settings"]["description"]
        assert "suggest_discovery_recipe" in tools[name]["settings"]["description"]


def test_snapshot_rejects_live_only_settings_with_the_contract_parameter_names(tmp_path):
    root = tmp_path / "campaign"
    advance = registered(root)
    forecast = {"expected_gain": 0, "rationale": "Qualify the development checkpoint."}
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        advance(action, settings, forecast=forecast)
    before = cycle.inspect(root)
    with pytest.raises(ValueError, match="registered parameters.*radius"):
        cycle.preview(root, "search", {"radius": 0.25, "groups": 8}, task=IntegerProblem(),
                      policy=IntegerPolicy(), expected_revision=before["revision"], mode="snapshot")
    assert cycle.inspect(root)["spent"] == before["spent"]
