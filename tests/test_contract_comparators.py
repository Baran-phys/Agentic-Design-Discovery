"""Public campaign accounting for the stage-one optimizer and signed optional arms."""
import json

import pytest

from agenticdd import cycle
from agenticdd.contract import digest
from agenticdd.problems import example_contract, get_task
from agenticdd.__main__ import main
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, IntegerProblem, example_data, specification


def endpoint():
    return dict(kind='best_score', target=1000, arm='nft', marginal_gain_threshold=0)


@pytest.mark.parametrize('controls', [[], ['frozen'], ['frozen', 'shuffled']])
def test_only_requested_arms_do_paid_work(tmp_path, controls):
    task, policy = IntegerProblem(), IntegerPolicy()
    c = specification(terminal_utility=endpoint())
    if controls:
        c['comparison_arms'] = controls
    view = cycle.create(tmp_path, c, example_data(), task=task, policy=policy, development=True)
    for stage, config in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        quote = cycle.preview(tmp_path, stage, config, task=task, policy=policy, expected_revision=view['revision'])
        if stage == 'search':
            assert quote['controls'] == controls
        previous = view['spent']
        view = cycle.advance(tmp_path, stage, config, task=task, policy=policy, expected_revision=view['revision'])
        assert view['spent'] - previous <= quote['reservation_upper_bound']
    assert list(sorted(view['arms'])) == sorted(['nft', *controls])
    evidence = cycle.evidence(tmp_path)
    assert all(len(arm['rows']) == SEARCH['groups'] * SEARCH['iterations'] * SEARCH['group_size']
               for arm in evidence['arms'].values())


def test_nevergrad_is_continued_from_train_only_at_matched_total_cost(tmp_path, capsys):
    ng = pytest.importorskip('nevergrad')
    c = example_contract('sign-determinant')
    c.update(terminal_utility=endpoint(), baseline_trials=2, cheap_trials=1, quality_bar=1000,
             budget=10000, source_plan={'train': 1, 'reference': 1, 'evaluations_per_root': 2,
                                        'max_evaluations': 10, 'seed': 17, 'optimizer': 'OnePlusOne'})
    c['costs'] = dict(c['costs'], repair_verify=10, fit_update=7)
    contract_path = tmp_path / 'contract.json'
    contract_path.write_text(json.dumps(c))
    root = tmp_path / 'campaign'
    main(['discovery', 'create', str(root), str(contract_path), '--development'])
    initial = json.loads(capsys.readouterr().out)
    assert initial['contract_hash'] == digest(c)
    source = root / 'nevergrad-source'
    source_receipt = json.loads((source / 'source.json').read_text())
    rows = [json.loads(line) for line in (source / 'evaluations.jsonl').read_text().splitlines()]
    selected = cycle.state(root)['data']['train'][0]['root']
    prefix = [r for r in rows if r['root'] == selected]
    assert len(prefix) == 2
    previous = initial
    for stage, config in [('baseline', {}), ('fit', dict(FIT, width=8))]:
        main(['discovery', 'step', str(root), stage, '--settings', json.dumps(config), '--revision', str(previous['revision'])])
        previous = json.loads(capsys.readouterr().out)
    comparison = previous['nevergrad_comparison']
    assert comparison['shared_source_cost'] == initial['spent']
    state = cycle.evidence(root)
    flow_cost = 2 * 10 + state['baseline']['certificate_charge'] + FIT['updates'] * 7
    assert comparison['flow_total_cost'] == initial['spent'] + flow_cost
    evidence = state['nevergrad']['rows']
    ng_cost = sum(row['charge'] for row in evidence)
    assert comparison['nevergrad_total_cost'] == initial['spent'] + ng_cost
    assert comparison['unspent_tariff_units'] == flow_cost - ng_cost
    assert 0 <= flow_cost - ng_cost < c['costs']['repair_verify'] + c['costs']['verify']
    assert previous['spent'] == initial['spent'] + flow_cost + ng_cost
    assert len(evidence) == 3 and {r['root'] for r in evidence} == {selected}
    task = get_task(c['task'])
    parameter, decode = task.nevergrad_space(ng, prefix[0]['root_seed'])
    parameter.random_state.seed(prefix[0]['optimizer_seed'])
    solver = ng.optimizers.OnePlusOne(parametrization=parameter, budget=source_receipt['train_solver_budget'], num_workers=1)
    for expected in [*prefix, *evidence]:
        candidate = solver.ask()
        assert decode(candidate.value) == expected['raw']
        solver.tell(candidate, expected['loss'])
    assert previous['arms']['nft']['archived'] == len(cycle.state(root)['data']['train'])


def test_matched_reservation_enforces_shared_cap(tmp_path, capsys):
    pytest.importorskip('nevergrad')
    c = example_contract('sign-determinant')
    c.update(terminal_utility=endpoint(), budget=380, quality_bar=1000, baseline_trials=2, cheap_trials=1,
             source_plan={'train': 1, 'reference': 1, 'evaluations_per_root': 1,
                          'max_evaluations': 3, 'seed': 17, 'optimizer': 'OnePlusOne'})
    path = tmp_path / 'signed.json'
    path.write_text(json.dumps(c))
    root = tmp_path / 'campaign'
    main(['discovery', 'create', str(root), str(path), '--development'])
    before = json.loads(capsys.readouterr().out)
    main(['discovery', 'preview', str(root), 'baseline', '--revision', '0'])
    quote = json.loads(capsys.readouterr().out)
    assert quote['reservation_upper_bound'] == 404 and not quote['affordable']
    with pytest.raises(SystemExit):
        main(['discovery', 'step', str(root), 'baseline', '--revision', '0'])
    assert cycle.inspect(root) == before


def test_refit_only_receives_verified_descendants_but_no_nft_updates(tmp_path):
    c = specification(terminal_utility=endpoint(), comparison_arms=['frozen', 'refit_only'])
    task, policy = IntegerProblem(), IntegerPolicy()
    view = cycle.create(tmp_path, c, example_data(), task=task, policy=policy, development=True)
    for stage, config in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        view = cycle.advance(tmp_path, stage, config, task=task, policy=policy, expected_revision=view['revision'])
    before = view['arms']
    view = cycle.advance(tmp_path, 'refit', FIT, task=task, policy=policy, expected_revision=view['revision'])
    after = view['arms']
    assert before['refit_only']['updates'] == 0 and before['refit_only']['added'] > 0
    assert after['refit_only']['checkpoint'] != before['refit_only']['checkpoint']
    assert after['refit_only']['dataset_version'] == 1 and after['frozen'] == before['frozen']
    assert after['refit_only']['cost'] - before['refit_only']['cost'] == FIT['updates']


def test_generated_default_and_supplied_data_stay_distinct(tmp_path, capsys):
    pytest.importorskip('nevergrad')
    c = example_contract('sign-determinant')
    c.update(terminal_utility=endpoint(), baseline_trials=1, cheap_trials=1, quality_bar=1000,
             budget=6000, source_plan={'train': 1, 'reference': 1, 'evaluations_per_root': 2,
                                       'max_evaluations': 10, 'seed': 17})
    path = tmp_path / 'contract.json'
    path.write_text(json.dumps(c))
    generated = tmp_path / 'generated'
    main(['discovery', 'create', str(generated), str(path), '--development'])
    assert json.loads(capsys.readouterr().out)['nevergrad_comparison']['optimizer'] == 'OnePlusOne'
    main(['discovery', 'step', str(generated), 'baseline', '--revision', '0'])
    assert json.loads(capsys.readouterr().out)['phase'] == 'fit'
    del c['source_plan']
    path.write_text(json.dumps(c))
    main(['discovery', 'create', str(tmp_path / 'supplied'), str(path),
          str(generated / 'nevergrad-source' / 'data.json'), '--development'])
    supplied = json.loads(capsys.readouterr().out)
    assert supplied['contract_hash'] == digest(c) and 'nevergrad_comparison' not in supplied
    assert not (tmp_path / 'supplied' / 'nevergrad-source').exists()


@pytest.mark.parametrize("optimizer", ["CmaFmin2", "NGOpt", "Carola9", "LognormalDiscreteOnePlusOne", "MultiLN"])
def test_unqualified_nevergrad_optimizer_refused_before_any_source_charge(tmp_path, optimizer):
    pytest.importorskip("nevergrad")
    from agenticdd.simulators import simulate_nevergrad

    c = example_contract("cube21")
    c["task"]["count"] = 4
    c["costs"]["repair_verify"] = 100
    plan = dict(train=1, reference=1, evaluations_per_root=2, max_evaluations=10,
                seed=17, optimizer=optimizer)
    c.update(budget=150000, source_plan=plan, terminal_utility=endpoint())
    # Twelve coordinates and 1502 training asks select the CmaFmin2 branch of NGOpt.
    directory = tmp_path / "source"
    with pytest.raises(ValueError, match=rf"{optimizer}.*OnePlusOne"):
        simulate_nevergrad(directory, c, get_task(c["task"]), **plan)
    assert not directory.exists()


@pytest.mark.parametrize("status", ["complete", "running"])
def test_implicit_optimizer_on_previous_source_survives_default_change(tmp_path, monkeypatch, status):
    import hashlib
    pytest.importorskip("nevergrad")
    from agenticdd import comparator, simulators

    c = example_contract("sign-determinant")
    c.update(budget=6000, terminal_utility=endpoint(),
             source_plan=dict(train=1, reference=1, evaluations_per_root=2, max_evaluations=10, seed=17))
    task = get_task(c["task"])
    with monkeypatch.context() as legacy:
        legacy.setattr(simulators, "DEFAULT_TARGET_OPTIMIZER", "NGOpt")
        original = comparator.acquire(tmp_path, c, task)
    assert original[1]["optimizer"] == "NGOpt"
    if status == "running":
        # Reconstruct the durable files at interruption of the first observation,
        # after its ledger row was written and before reservation of the second.
        source = tmp_path / "nevergrad-source"
        ledger = source / "evaluations.jsonl"
        first = ledger.read_bytes().splitlines(keepends=True)[0]
        row = json.loads(first)
        pending = {key: row[key] for key in ("split", "root", "root_index", "root_seed",
                                             "optimizer_seed", "step", "repair_seed", "raw")}
        retained = dict(original[1], status="running", evaluations=1, pending=pending,
                        continuation_roots=[], source_cost=c["costs"]["repair_verify"],
                        ledger_sha256=hashlib.sha256(b"").hexdigest())
        del retained["data_hash"], retained["public_candidates"]
        (source / "source.json").write_text(json.dumps(retained))
        ledger.write_bytes(first)
        (source / "contract.json").unlink()
        (source / "data.json").unlink()
    assert comparator.acquire(tmp_path, c, task) == original


def test_pre_target_cli_simulation_keeps_ngopt_default(tmp_path, capsys):
    pytest.importorskip("nevergrad")
    c = example_contract("sign-determinant")
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(c))
    output = tmp_path / "source"
    main(["discovery", "simulate", str(output), "--contract", str(contract), "--train", "1",
          "--reference", "1", "--evaluations-per-root", "2", "--max-evaluations", "12"])
    paths = json.loads(capsys.readouterr().out)
    assert paths["source"] == str(output / "source.json")
    assert json.loads((output / "source.json").read_text())["optimizer"] == "NGOpt"


def test_frozen_comparison_uses_registered_record_at_common_total_cost(tmp_path):
    c = specification(terminal_utility=endpoint(), comparison_arms=['frozen'])
    task, policy = IntegerProblem(), IntegerPolicy()
    view = cycle.create(tmp_path, c, example_data(), task=task, policy=policy, development=True)
    for stage, config in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        view = cycle.advance(tmp_path, stage, config, task=task, policy=policy, expected_revision=view['revision'])
    result = view['comparison']
    assert result['kind'] == 'best_score'
    horizon = result['common_cost_horizon']
    assert horizon == min(a['cost'] for a in view['arms'].values())
    assert horizon > c['baseline_trials'] + FIT['updates']
    assert result['utility_by_arm']['nft'] == result['utility_by_arm']['frozen']
    assert result['utility_by_arm']['frozen'] >= 100


def test_public_marvin_creates_source_and_verifies_continuation_witness(tmp_path, capsys):
    pytest.importorskip('nevergrad')
    c = example_contract('sign-determinant')
    c.update(terminal_utility=dict(endpoint(), kind='new_classes'), baseline_trials=16, cheap_trials=1,
             capture_score=0, quality_bar=0, budget=10000, source_plan={'train': 1, 'reference': 1,
             'evaluations_per_root': 2, 'max_evaluations': 10, 'seed': 17, 'optimizer': 'OnePlusOne'})
    path = tmp_path / 'contract.json'
    path.write_text(json.dumps(c))
    root = tmp_path / 'campaign'
    main(['create', str(root), '--contract', str(path), '--model', 'external', '--development'])
    assert json.loads(capsys.readouterr().out)['nevergrad_comparison']['optimizer'] == 'OnePlusOne'
    main(['discovery', 'step', str(root), 'baseline', '--revision', '0'])
    after = json.loads(capsys.readouterr().out)
    assert after['nevergrad_comparison']['nevergrad_utility'] > 0
    certs = cycle.state(root)['nevergrad']['certificates']
    index = str(next(i for i, cert in enumerate(certs) if cert['stage'] == 'nevergrad'))
    main(['discovery', 'verify', str(root), index, '--arm', 'nevergrad'])
    result = json.loads(capsys.readouterr().out)
    assert result['verified'] and result['stage'] == result['arm'] == 'nevergrad'
    assert result['key'] in cycle.state(root)['nevergrad']['certified_classes']
    with cycle._db(root) as db:
        state = cycle._load(db)
        state['nevergrad']['rows'][result['offset']]['repair_seed'] += 1
        cycle._save(db, state)
    with pytest.raises(SystemExit):
        main(['discovery', 'verify', str(root), index, '--arm', 'nevergrad'])


def test_frozen_certificate_page_and_replay_use_its_own_search(tmp_path):
    from agenticdd.cli import page
    c = specification(terminal_utility=endpoint(), comparison_arms=['frozen'])
    from agenticdd.contract import seed_for
    proposals = {seed_for(c, 'action', it, group, i): 100 + it * 20 + group * 4 + i
                 for it in range(2) for group in range(2) for i in range(4)}

    class DivergingPolicy(IntegerPolicy):
        def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
            if parent is not None:
                return proposals[seed] + (200 if 'update' in checkpoint else 0)
            return super().sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints, zero=zero)

    task, policy = IntegerProblem(), DivergingPolicy(capture_draw=44)
    view = cycle.create(tmp_path, c, example_data(), task=task, policy=policy, development=True)
    for stage, config in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        view = cycle.advance(tmp_path, stage, config, task=task, policy=policy, expected_revision=view['revision'])
    rows = page(tmp_path, 'certificates', arm='frozen', limit=32)['rows']
    captured = next(i for i, row in enumerate(rows) if row['stage'] == 'capture')
    assert cycle.replay_certificate(tmp_path, captured, arm='frozen', task=task)['stage'] == 'capture'
    idx = len(rows) - 1
    assert rows[idx]['stage'] == 'search' and rows[idx]['score'] < max(r['score'] for r in cycle.state(tmp_path)['certificates'][:idx])
    assert rows[idx]['arm'] == 'frozen'
    assert cycle.replay_certificate(tmp_path, idx, arm='frozen', task=task)['key'] == rows[idx]['key']
    with cycle._db(tmp_path) as db:
        state = cycle._load(db)
        state['arms']['frozen']['endpoint']['certificates'][idx]['cost'] += 1
        cycle._save(db, state)
    with pytest.raises(ValueError, match='cost'):
        cycle.replay_certificate(tmp_path, idx, arm='frozen', task=task)


def test_source_simulator_rejects_conflicting_contract_plan_before_spending(tmp_path):
    from agenticdd.simulators import simulate_nevergrad
    c = example_contract('sign-determinant')
    c.update(terminal_utility=endpoint(), source_plan=dict(train=1, reference=1, evaluations_per_root=2,
             max_evaluations=10, seed=17, optimizer='OnePlusOne'))
    with pytest.raises(ValueError, match='source plan'):
        simulate_nevergrad(tmp_path / 'inputs', c, get_task(c['task']), **dict(c['source_plan'], evaluations_per_root=3))
    assert not (tmp_path / 'inputs').exists()


def test_legacy_generated_data_can_be_reused_as_supplied_for_a_new_target(tmp_path, capsys):
    pytest.importorskip('nevergrad')
    c = example_contract('sign-determinant')
    path = tmp_path / 'contract.json'
    path.write_text(json.dumps(c))
    source = tmp_path / 'source'
    main(['discovery', 'simulate', str(source), '--contract', str(path), '--train', '1', '--reference', '1',
          '--seed', '19', '--evaluations-per-root', '2', '--max-evaluations', '10', '--optimizer', 'OnePlusOne'])
    original = tmp_path / 'prior'
    main(['discovery', 'create', str(original), str(source / 'contract.json'), str(source / 'data.json')])
    capsys.readouterr()
    revised = json.loads((source / 'contract.json').read_text())
    revised.update(version='revised-target', terminal_utility=endpoint())
    path.write_text(json.dumps(revised))
    main(['discovery', 'revise', str(tmp_path / 'revised'), str(original), str(path), str(source / 'data.json'), '--development'])
    view = json.loads(capsys.readouterr().out)
    assert view['nevergrad_comparison']['available'] is False
    assert 'optimizer prefixes' in view['nevergrad_comparison']['reason']


def test_discovery_only_uses_nevergrad_source_without_buying_matched_work(tmp_path, capsys):
    pytest.importorskip("nevergrad")
    c = example_contract("sign-determinant")
    c.update(terminal_utility=endpoint(), baseline_trials=2, cheap_trials=1, quality_bar=1000,
             budget=10000, source_plan={"train": 1, "reference": 1, "evaluations_per_root": 2,
                                       "max_evaluations": 10, "seed": 17, "continue_at_equal_cost": False})
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c))
    campaign = tmp_path / "campaign"
    main(["discovery", "create", str(campaign), str(path), "--development"])
    view = json.loads(capsys.readouterr().out)
    assert "nevergrad_comparison" not in view
    assert (campaign / "nevergrad-source" / "evaluations.jsonl").is_file()
    main(["discovery", "step", str(campaign), "baseline", "--revision", "0"])
    updated = json.loads(capsys.readouterr().out)
    evidence = cycle.state(campaign)
    assert updated["spent"] - view["spent"] == (2 * c["costs"]["repair_verify"]
                                               + evidence["baseline"]["certificate_charge"])
    assert "nevergrad" not in evidence


@pytest.mark.parametrize("invalid", [0, "false", None])
def test_comparator_choice_is_an_explicit_boolean(invalid):
    from agenticdd.simulators import source_parameters

    c = example_contract("sign-determinant")
    c["source_plan"] = {"train": 1, "reference": 1, "evaluations_per_root": 1,
                        "max_evaluations": 2, "continue_at_equal_cost": invalid}
    with pytest.raises(ValueError, match="boolean"):
        source_parameters(c, get_task(c["task"]))


@pytest.mark.parametrize("continue_search", [False, True])
def test_training_root_uses_registered_optimizer_horizon(tmp_path, monkeypatch, continue_search):
    pytest.importorskip("nevergrad")
    from agenticdd import comparator, simulators

    c = example_contract("sign-determinant")
    c.update(budget=6000, terminal_utility=endpoint(),
             source_plan=dict(train=1, reference=1, evaluations_per_root=2, max_evaluations=10,
                              seed=17, continue_at_equal_cost=continue_search))
    calls = []
    original = simulators.solver_for

    def observe(ng, task, optimizer, root_seed, optimizer_seed, budget):
        calls.append(budget)
        return original(ng, task, optimizer, root_seed, optimizer_seed, budget)

    monkeypatch.setattr(simulators, "solver_for", observe)
    _, receipt = comparator.acquire(tmp_path, c, get_task(c["task"]))
    expected = 2 + (c["budget"] // c["costs"]["repair_verify"] if continue_search else 0)
    assert receipt["train_solver_budget"] == expected
    assert calls[0] == expected and calls[-1] == 2


@pytest.mark.parametrize("public_hit, expected_charge", [(False, 26), (True, 4)])
def test_minimum_grant_funds_paired_recovery_and_settles_public_hit(tmp_path, monkeypatch, public_hit, expected_charge):
    pytest.importorskip("nevergrad")
    from agenticdd.contract import seed_for
    from test_public_hit_settlement import advance, contract_for, signed_fixture

    plan = dict(train=1, reference=1, seed=17, evaluations_per_root=1, max_evaluations=3, optimizer="OnePlusOne")
    contract = contract_for(100, capture_trials=2, capture_score=10, budget=60, source_plan=plan)
    ref_root = "nevergrad:reference:" + digest([contract["task"], IntegerProblem.version, 17, "reference", 0])
    ref_seed = seed_for(plan, ref_root, "repair", 0)

    class PairedTask(IntegerProblem):
        target_seed = None

        def nevergrad_space(self, ng, root_seed):
            return ng.p.Scalar(init=0.), round

        def repair(self, raw, config, seed):
            if seed == self.target_seed:
                return 180
            return 3 if seed == ref_seed else 2

    task, policy = PairedTask(), IntegerPolicy()
    checked = signed_fixture(monkeypatch, task)
    cycle.create(tmp_path, contract, None, task=task, policy=policy)
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        state = advance(tmp_path, task, policy, action, settings)
    spent = state["spent"]
    request = cycle.suggest_refit(tmp_path, state["revision"])["budget_review"]
    assert (spent, request["remaining"], request["minimum_additional_units"]) == (40, 20, 17)
    state = cycle.review_budget(tmp_path, request["request_id"], additional_units=17)
    advice = cycle.suggest_refit(tmp_path, state["revision"])
    assert advice["required"] == state["remaining"] == 37
    if public_hit:
        comp = cycle.state(tmp_path)["nevergrad"]
        prefix = comp["roots"][0]
        next_step = len(prefix["prefix"]) + len(comp["rows"])
        task.target_seed = seed_for(comp, prefix["root"], "repair", next_step)

    state = advance(tmp_path, task, policy, "refit", advice["settings"])
    if public_hit:
        reason = state["stop_reason"]
        assert state["phase"] == "target_reached" and reason["ledger"] == "nevergrad" and checked == [180]
        cert = cycle.replay_certificate(tmp_path, reason["certificate_index"], arm="nevergrad", task=task)
        assert cert["verified"] and cert["score"] == 180
    else:
        state = advance(tmp_path, task, policy, "capture", advice["capture_settings"])
        assert state["phase"] == "capture_inconclusive" and checked == []
    assert state["spent"] - spent == expected_charge
    assert state["remaining"] == advice["required"] - expected_charge
