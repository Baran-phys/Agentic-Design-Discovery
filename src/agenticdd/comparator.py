"""Continue the public stage-one Nevergrad optimizers with the campaign's total Flow budget."""
from copy import deepcopy
from contextlib import closing
import json
from pathlib import Path

from agenticdd import simulators, stages, success
from agenticdd.contract import digest, score_value, seed_for


def acquire(root, contract, task):
    """Publish the generated source without modifying the approved campaign contract."""
    from agenticdd.cycle import _db, _writer
    from agenticdd.contract import encoded
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    directory = root / 'nevergrad-source'
    with _writer(root):
        if (root / 'campaign.json').exists():
            raise ValueError('Campaign already exists')
        if (root / 'discovery.sqlite3').exists():
            with closing(_db(root)) as db:
                # Registration can stop after creating the schema and before its first commit.
                table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='campaign'").fetchone()
                if table and db.execute("SELECT 1 FROM campaign").fetchone():
                    raise ValueError('Campaign already exists')
        path = directory / 'source.json'
        retained = json.loads(path.read_text()) if path.exists() else None
        plan = simulators.source_parameters(contract, task, retained=retained)
        if not retained or retained.get('status') != 'complete':
            simulators.simulate_nevergrad(directory, contract, task, **plan, resume=directory.exists())
        published = json.loads((directory / 'contract.json').read_text())
        data = json.loads((directory / 'data.json').read_text())
        receipt = simulators.read_receipt(directory / 'data.json', published)
        simulators.validate_source(published, digest(data), task, receipt, reusing_previous_source=False)
        if (encoded(receipt['input_contract']) != encoded(contract)
                or any(receipt[key] != value for key, value in plan.items())):
            raise ValueError('The retained source differs from the contracted acquisition plan')
    return data, receipt


def initialize(state, receipt, task=None):
    if not success.enabled(state["contract"]):
        return
    if receipt is None:
        if state["contract"].get("discovery_protocol") == 3:
            shared = state["setup_cost"]
            state["nevergrad"] = dict(backend="restart_repair", optimizer="RestartRepair",
                seed=state["contract"].get("seed", 0), roots=[], rows=[], shared_source_cost=shared,
                flow_total_cost=shared, nevergrad_total_cost=shared, unmatched_reserved=0,
                certified_best=state.get("certified_best"), certified_classes=deepcopy(state.get("certified_classes", {})),
                certificates=deepcopy(state["certificates"]), first_target_cost=shared if success.reached(state) else None)
            if callable(getattr(task, "nevergrad_space", None)):
                import nevergrad as ng
                contract = state["contract"]
                root = "supplied:classical"
                state["nevergrad"].update(backend="supplied_nevergrad", optimizer="OnePlusOne",
                    backend_version=ng.__version__, train_solver_budget=max(1, contract["budget"] // contract["costs"]["repair_verify"]),
                    roots=[dict(root=root, root_seed=seed_for(contract, root, "root"),
                                optimizer_seed=seed_for(contract, root, "optimizer") % 2**32, prefix=[])])
        return
    if not state['contract'].get('source_plan', {}).get('continue_at_equal_cost', True):
        state['acquisition_receipt'] = receipt
        state['acquisition_sha256'] = digest(receipt)
        return
    roots = receipt.get('continuation_roots')
    if not roots:
        if 'target' in receipt['input_contract'].get('terminal_utility', {}):
            raise ValueError('This source receipt omitted the training optimizer prefixes needed for continuation')
        state['nevergrad_unavailable'] = 'Historical source has no recorded optimizer prefixes for continuation'
        return
    if [r['root'] for r in roots] != [r['root'] for r in state['data']['train']]:
        raise ValueError('Nevergrad continuation roots must match the public training split')
    shared = state['setup_cost']
    state['nevergrad'] = dict(source_hash=digest(receipt), backend_version=receipt['backend_version'],
        optimizer=receipt['optimizer'], seed=receipt['seed'], train_solver_budget=receipt['train_solver_budget'],
        roots=roots, source_metadata={k: v for k, v in receipt.items() if k != 'continuation_roots'},
        rows=[], shared_source_cost=shared, flow_total_cost=shared, nevergrad_total_cost=shared,
        certified_best=state.get('certified_best'), certified_classes=deepcopy(state.get('certified_classes', {})),
        certificates=deepcopy(state['certificates']), unmatched_reserved=0,
        first_target_cost=shared if success.reached(state) else None)


def _mathematical_state(state):
    comp = state['nevergrad']
    return {**{k: state[k] for k in ('contract', 'contract_hash', 'pending')},
            **{k: comp[k] for k in ('certified_best', 'certified_classes', 'certificates')}}


def report(state):
    comp = state['nevergrad']
    return dict(available=not comp['unmatched_reserved'], optimizer=comp['optimizer'], endpoint=state['contract']['terminal_utility']['kind'],
        designated_arm=state['contract']['terminal_utility']['arm'],
        additional_control_cost=sum(e.get('control_charge', 0) for e in state['history']), training_roots=len(comp['roots']), draws=len(comp['rows']),
        shared_source_cost=comp['shared_source_cost'], flow_total_cost=comp['flow_total_cost'],
        nevergrad_total_cost=comp['nevergrad_total_cost'],
        unspent_tariff_units=comp['flow_total_cost'] - comp['nevergrad_total_cost'],
        flow_utility=success.value(state), nevergrad_utility=success.value(_mathematical_state(state)),
        first_target_cost=comp['first_target_cost'], unmatched_reserved=comp['unmatched_reserved'])


def continue_to_cost(state, flow_charge, task):
    comp = state.get('nevergrad')
    if not comp or not flow_charge:
        return 0
    restart = comp.get("backend") == "restart_repair"
    if not restart:
        import nevergrad as ng
        if ng.__version__ != comp["backend_version"]:
            raise ValueError("The Nevergrad version differs from the stage-one optimizer")
    contract = state['contract']
    prices = contract['costs']
    start = comp['nevergrad_total_cost']
    comp['flow_total_cost'] += flow_charge
    room = comp['flow_total_cost'] - start
    roots = comp['roots']
    sessions = {}
    exact = _mathematical_state(state)
    known = success.source_keys(state)
    while room >= prices['repair_verify'] + prices['verify']:
        if restart:
            step = len(comp["rows"])
            root = {"root": f"classical:restart:{step}"}
            raw = task.random_start(seed_for(comp, "restart", step))
        else:
            index = len(comp['rows']) % len(roots)
            root = roots[index]
            if index not in sessions:
                solver, decode = simulators.solver_for(ng, task, comp['optimizer'], root['root_seed'],
                                                        root['optimizer_seed'], comp['train_solver_budget'])
                # Replay only the optimizer protocol. No previously charged repair or verifier runs again.
                for previous in [*root['prefix'], *comp['rows'][index::len(roots)]]:
                    request = solver.ask()
                    if decode(request.value) != previous['raw']:
                        raise ValueError('Nevergrad ask/tell replay diverged from its recorded proposal')
                    solver.tell(request, previous['loss'])
                sessions[index] = solver, decode
            solver, decode = sessions[index]
            step = solver.num_ask
            candidate = solver.ask()
            raw = decode(candidate.value)
        repair_seed = seed_for(comp, root['root'], 'repair', step)
        row = stages.repaired(task, contract, raw, repair_seed, retain_input=True)
        eligible = stages.satisfies_constraints(task, row, contract)
        loss = simulators.loss_for(row['score'] if eligible else contract['invalid_reward'])
        if not restart:
            solver.tell(candidate, loss)
        origin = dict(stage='nevergrad', arm='nevergrad', offset=len(comp['rows']))
        if restart:
            origin.update(stage="classical", arm="classical_restart")
        extra = success.consider(exact, task, row, origin, known)
        cost = prices['repair_verify'] + extra
        comp['nevergrad_total_cost'] += cost
        room -= cost
        if extra:
            exact['certificates'][-1]['cost'] = comp['nevergrad_total_cost']
        if comp['first_target_cost'] is None and success.reached(exact):
            comp['first_target_cost'] = comp['nevergrad_total_cost']
        comp['rows'].append(dict(root=root['root'], step=step, raw=raw, loss=loss, repair_seed=repair_seed,
                                 charge=cost, standalone_cost=comp['nevergrad_total_cost'],
                                 **({'origin':'classical_restart'} if restart else {}), **row))
        if contract.get('discovery_protocol') == 3 and success.any_public_hit(contract) and comp['first_target_cost'] is not None:
            break
    comp['certified_best'] = exact['certified_best']
    return comp['nevergrad_total_cost'] - start


def start_arm(state, name):
    arm = state['arms'][name]
    arm['cost'] += state['baseline']['cost_bound']
    arm['utility_history'] = [{'cost': arm['cost'], 'utility': success.value(state)}]
    if name != state['contract']['terminal_utility']['arm']:
        arm['endpoint'] = dict(certified_best=state.get('certified_best'),
            certified_classes=deepcopy(state.get('certified_classes', {})), certificates=deepcopy(state['certificates']))


def consider_arm(state, name, task, row, origin, known, constraints):
    """Use the designated campaign ledger or the matched arm's isolated certificate ledger."""
    arm = state['arms'][name]
    ledger = arm.get('endpoint')
    exact = state if ledger is None else dict(ledger, contract=state['contract'], contract_hash=state['contract_hash'],
                                              pending=state['pending'])
    extra = success.consider(exact, task, row, origin, known, constraints)
    if extra:
        arm['cost'] += extra
        cost = arm['cost'] + state.get('tuning_cost', 0)
        if ledger is not None:
            ledger['certified_best'] = exact['certified_best']
            ledger['certificates'][-1]['cost'] = cost
        arm['utility_history'].append(dict(cost=cost, utility=success.value(exact), origin=origin))
    return extra


def compare_arms(state):
    arms = state['arms']
    if len(arms) < 2:
        return None
    horizon = min(arm['cost'] for arm in arms.values()) + state.get('tuning_cost', 0)
    return dict(kind=state['contract']['terminal_utility']['kind'], common_cost_horizon=horizon,
                utility_by_arm={name: next(r['utility'] for r in reversed(arm['utility_history']) if r['cost'] <= horizon)
                                for name, arm in arms.items()})


def source_receipt(state):
    """Authenticate the original public acquisition and continuation state under the campaign contract."""
    if 'acquisition_receipt' in state:
        receipt, expected = state['acquisition_receipt'], state['acquisition_sha256']
    else:
        comp = state['nevergrad']
        receipt = dict(comp['source_metadata'], continuation_roots=comp['roots'])
        expected = comp['source_hash']
        if any(comp[k] != receipt[k] for k in ('seed', 'optimizer', 'backend_version', 'train_solver_budget')):
            raise ValueError('Comparator differs from its stage-one optimizer receipt')
    contract = state['contract']
    if digest(receipt) != expected or expected != contract.get('source_receipt_hash', expected):
        raise ValueError('Comparator differs from its stage-one optimizer receipt')
    if 'source_receipt_hash' not in contract and receipt['input_contract_hash'] != state['contract_hash']:
        raise ValueError('Acquisition input contract differs from the signed contract')
    if receipt['data_hash'] != state['data_hash']:
        raise ValueError('Optimizer receipt differs from the verified source population')
    return receipt


def verify(state, db, index, task):
    """Rebuild each training optimizer and independently reproduce the settled comparator claim."""
    comp = state['nevergrad']
    cert = comp['certificates'][index]
    if cert['stage'] in ('source', 'acquisition'):
        if cert != state['certificates'][index]:
            raise ValueError('Comparator and campaign disagree on their shared source certificate')
        return success.replay(state, db, index, task)
    restart = comp.get("backend") == "restart_repair"
    expected_origin = ("classical", "classical_restart") if restart else ("nevergrad", "nevergrad")
    if (cert["stage"], cert["arm"]) != expected_origin:
        raise ValueError("Unknown comparator certificate origin")
    supplied = comp.get('backend') in ('supplied_nevergrad', 'restart_repair')
    receipt = None if supplied else source_receipt(state)
    contract = state['contract']
    train = {r['root']: r for r in state['data']['train']}
    for root in ([] if supplied else comp['roots']):
        best = None
        for step, prefix in enumerate(root['prefix']):
            if prefix.get('disposition') == 'interrupted':
                if prefix['loss'] != simulators.loss_for(contract['invalid_reward']):
                    raise ValueError('Interrupted source reservation must carry the registered failure loss')
                # No repair outcome was committed. Replay its ask/tell but never award a witness for it.
                continue
            rs = seed_for(receipt, root['root'], 'repair', step)
            row = stages.repaired(task, contract, prefix['raw'], rs)
            admissible = stages.satisfies_constraints(task, row, contract)
            objective = row['score'] if admissible else contract['invalid_reward']
            if prefix['loss'] != simulators.loss_for(objective):
                raise ValueError('Source optimizer loss does not match the independently repaired proposal')
            if admissible and (best is None or score_value(row['score']) > score_value(best['score'])):
                best = row
        if best is None or best['object'] != train[root['root']]['object']:
            raise ValueError('Optimizer prefix differs from its retained training winner')
    public = [r for r in state['certificates'] if r['stage'] in ('source', 'acquisition')]
    shared = comp['shared_source_cost']
    audit = {**state, 'nevergrad': dict(comp, rows=[], certificates=deepcopy(public),
        certified_best=max((r['score'] for r in public), key=score_value, default=None),
        certified_classes=({r['key']: i for i,r in enumerate(public)} if contract['terminal_utility']['kind']=='new_classes' else {}),
        first_target_cost=None, nevergrad_total_cost=shared, flow_total_cost=shared)}
    for event in state['history']:
        if 'flow_charge' not in event:
            continue
        audit['pending'] = event
        charge = continue_to_cost(audit, event['flow_charge'], task)
        if charge != event['nevergrad_charge']:
            raise ValueError('Replayed Nevergrad charge disagrees with settled stage')
        rebuilt = audit['nevergrad']
        if len(rebuilt['certificates']) > index:
            if (rebuilt['certificates'][index] != cert or rebuilt['rows'] != comp['rows'][:len(rebuilt['rows'])]):
                raise ValueError('Comparator witness or originating repair disagrees with independent replay')
            if state.get('admission'):
                success.independent_membership(state, cert, comp['certificates'][:index])
            return dict(verified=True, index=index, **cert)
    raise ValueError('Comparator certificate has no matching settled stage')
