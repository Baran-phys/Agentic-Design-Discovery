"""Generate an optional verified stage-one source before creating a discovery campaign."""

import hashlib
import json
import math
import time
from itertools import islice
from pathlib import Path

from agenticdd.contract import digest, encoded, integer, keys, score_value, seed_for, validate
from agenticdd import stages, success, source_sizing


DEFAULT_TARGET_OPTIMIZER = 'OnePlusOne'


def _save(path, value):
    temporary = path.with_suffix('.tmp')
    if value.get("status") == "running" and "sizing_started_unix" in value:
        # The append-only observations reconstruct every completed optimizer prefix on resume.
        value = {**value, "continuation_roots": []}
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _public_representatives(path, contract):
    """Retain the public class representatives and the original crossing of a signed public target."""
    best = {}
    first_hit = None
    track_hit = success.any_public_hit(contract)
    with path.open('rb') as ledger:
        for line in ledger:
            row = json.loads(line)
            if row['split'] != 'train' or not row.get('admissible'):
                continue
            if track_hit and first_hit is None and success.hit_score(contract, row['score']):
                first_hit = row
            previous = best.get(row['key'])
            if previous is None or score_value(row['score']) > score_value(previous['score']):
                best[row['key']] = row
    rows = list(best.values())
    if track_hit:
        if first_hit is not None and best[first_hit['key']] is not first_hit:
            rows.append(first_hit)
        rows.sort(key=lambda r: (r['root_index'], r['step']))
    return rows


def source_parameters(contract, task, *, retained=None):
    plan = contract['source_plan']
    keys(plan, {'train', 'reference', 'evaluations_per_root', 'max_evaluations'},
         {'seed', 'optimizer', 'continue_at_equal_cost', 'sizing'})
    if type(plan.get('continue_at_equal_cost', True)) is not bool:
        raise ValueError('continue_at_equal_cost must be a boolean')
    for key in ('train', 'reference', 'evaluations_per_root'):
        integer(plan[key], key, 1)
    integer(plan['max_evaluations'], 'source evaluation cap',
            (plan['train'] + plan['reference']) * plan['evaluations_per_root'])
    integer(plan.get('seed', contract.get('seed', 0)), 'source seed', 0)
    if contract.get("discovery_protocol") == 3:
        if not plan.get("continue_at_equal_cost", True):
            raise ValueError("Protocol 3 generated data require cost-matched classical continuation")
        sizing = plan.get("sizing")
        if not isinstance(sizing, dict):
            raise ValueError("Protocol 3 generated data require a measured source sizing plan")
        source_sizing.allocation(sizing)
        if sizing["pilot_roots"] > plan["train"] or sizing["max_train"] < plan["train"]:
            raise ValueError("Expected pilot_roots <= minimum train <= max_train")
    elif "sizing" in plan:
        raise ValueError("Measured source sizing requires protocol 3")
    # Older publications and interrupted acquisitions used NGOpt when the contract omitted its name.
    default = 'NGOpt' if retained and retained.get('optimizer') == 'NGOpt' else DEFAULT_TARGET_OPTIMIZER
    if not isinstance(plan.get('optimizer', default), str) or not callable(getattr(task, 'nevergrad_space', None)):
        raise ValueError('A generated source requires a Nevergrad-compatible problem and optimizer')
    parameters = {k: v for k, v in plan.items() if k not in ('continue_at_equal_cost', 'sizing')}
    return dict({'seed': contract.get('seed', 0), 'optimizer': default}, **parameters)


def solver_for(ng, task, optimizer, root_seed, optimizer_seed, budget):
    parameter, decode = task.nevergrad_space(ng, root_seed)
    parameter.random_state.seed(optimizer_seed)
    return ng.optimizers.registry[optimizer](parametrization=parameter, budget=budget, num_workers=1), decode


def loss_for(score):
    try:
        loss = -float(score_value(score))
    except OverflowError as error:
        raise ValueError('Nevergrad requires a finite floating-point loss') from error
    if not math.isfinite(loss):
        raise ValueError('Nevergrad requires a finite floating-point loss')
    return loss


def _observe_source(task, contract, entry, receipt, out, ledger, ledger_hash):
    # Reserve one repair and verification before invoking task code. A killed
    # process leaves the pending draw and its tariff in the running receipt.
    if "sizing_started_unix" in receipt and time.time() >= (
        receipt["sizing_started_unix"] + source_sizing.allocation(contract["source_plan"]["sizing"])
    ):
        raise ValueError("Source physical allocation exhausted before verifier dispatch")
    receipt['evaluations'] += 1
    receipt['source_cost'] += contract['costs']['repair_verify']
    receipt['ledger_sha256'] = ledger_hash.hexdigest()
    receipt['pending'] = entry
    _save(out / 'source.json', receipt)
    try:
        row = stages.repaired(task, contract, entry['raw'], entry['repair_seed'], retain_input='train_solver_budget' in receipt)
        entry.update(row)
        eligible = row['valid'] and task.admissible(row['object'], contract['constraints'])
        entry['admissible'] = bool(eligible)
        loss = loss_for(row['score'] if eligible else contract['invalid_reward'])
        entry['loss'] = loss
    except BaseException as error:
        entry['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        line = encoded(entry) + b'\n'
        ledger.write(line)
        ledger.flush()
        ledger_hash.update(line)
        receipt.pop('pending')
    return entry


def _root_winner(ng, task, contract, split, index, evaluations, receipt, out, ledger, ledger_hash, history):
    identity = digest([contract['task'], task.version, receipt['seed'], split, index])
    root_id = f'nevergrad:{split}:{identity}'
    root_seed = int(identity[:15], 16)
    optimizer_seed = seed_for(receipt, root_id, 'optimizer') % 2**32
    horizon = receipt.get('train_solver_budget', evaluations) if split == 'train' else evaluations
    solver, decode = solver_for(ng, task, receipt['optimizer'], root_seed, optimizer_seed, horizon)
    prefix = []
    best = None
    for step in range(evaluations):
        candidate = solver.ask()
        repair_seed = seed_for(receipt, root_id, 'repair', step)
        raw = decode(candidate.value)
        entry = dict(split=split, root=root_id, root_index=index, root_seed=root_seed,
                     optimizer_seed=optimizer_seed, step=step, repair_seed=repair_seed, raw=raw)
        row = next(history, None)
        if row is None:
            row = _observe_source(task, contract, entry, receipt, out, ledger, ledger_hash)
        elif any(row.get(k) != v for k, v in entry.items()) or 'error' in row:
            raise ValueError('Saved source acquisition disagrees with optimizer replay or contains a failed call')
        eligible = row['admissible']
        objective = score_value(row['score'] if eligible else contract['invalid_reward'])
        loss = row['loss']
        if loss != loss_for(row['score'] if eligible else contract['invalid_reward']):
            raise ValueError('The retained source loss differs from the contracted objective')
        solver.tell(candidate, loss)
        if 'train_solver_budget' in receipt and split == 'train':
            observed_step = {'raw': raw, 'loss': loss}
            if row.get('disposition') == 'interrupted':
                observed_step['disposition'] = 'interrupted'
            prefix.append(observed_step)
        if eligible and (best is None or objective > best[0]):
            best = objective, row
    return root_id, None if best is None else best[1], dict(root=root_id, root_seed=root_seed,
        optimizer_seed=optimizer_seed, prefix=prefix)


def simulate_nevergrad(out, contract, task, *, train, reference, seed, optimizer=None,
                       evaluations_per_root, max_evaluations=None, resume=False):
    """Retain one exact best admissible observation per completed optimizer restart."""
    validate(contract, task)
    integer(train, 'train', 1)
    integer(reference, 'reference', 1)
    integer(seed, 'seed', 0)
    integer(evaluations_per_root, 'evaluations_per_root', 1)
    minimum = (train + reference) * evaluations_per_root
    if max_evaluations is None:
        max_evaluations = minimum
    integer(max_evaluations, 'maximum source evaluation budget', minimum)
    out = Path(out)
    retained = json.loads((out / 'source.json').read_text()) if resume and (out / 'source.json').is_file() else None
    targeted = 'target' in contract.get('terminal_utility', {})
    if 'source_plan' in contract:
        plan = source_parameters(contract, task, retained=retained)
        if optimizer is None:
            optimizer = plan['optimizer']
        requested = dict(train=train, reference=reference, seed=seed, optimizer=optimizer,
                         evaluations_per_root=evaluations_per_root, max_evaluations=max_evaluations)
        if requested != plan:
            raise ValueError('The requested optimizer settings differ from the contracted source plan')
    elif optimizer is None:
        optimizer = retained['optimizer'] if retained else (DEFAULT_TARGET_OPTIMIZER if targeted else 'NGOpt')
    previous_cost = contract.get('source_cost', 0)
    # Every public candidate might improve the mathematical record. Reserve certification before acquisition.
    maximum_public_draws = max_evaluations - reference * evaluations_per_root
    extra_verifications = maximum_public_draws if 'target' in contract.get('terminal_utility', {}) else 0
    extra_verifications += int(success.any_public_hit(contract))
    sizing = contract.get("source_plan", {}).get("sizing")
    maximum_train = min(sizing["max_train"], max_evaluations // evaluations_per_root - reference) if sizing else train
    verification = (maximum_train + reference + extra_verifications) * contract['costs']['verify']
    if previous_cost + max_evaluations * contract['costs']['repair_verify'] + verification > contract['budget']:
        raise ValueError('Source budget and retained-object verification exceed the contract budget')
    if not callable(getattr(task, 'nevergrad_space', None)):
        raise ValueError('The registered task must implement nevergrad_space for this source')
    try:
        import nevergrad as ng
    except ImportError as error:
        raise ValueError("Nevergrad is optional. Install the 'nevergrad' extra to use this simulator") from error
    if optimizer not in ng.optimizers.registry:
        raise ValueError(f'Unknown Nevergrad optimizer {optimizer!r}')
    if targeted and retained is None and optimizer != DEFAULT_TARGET_OPTIMIZER:
        raise ValueError(f'{optimizer} has not qualified for cross-process continuation. '
                         f'Choose the registered {DEFAULT_TARGET_OPTIMIZER} optimizer for a new targeted source.')

    receipt = dict(schema='agenticdd.nevergrad-source.v1', status='running', backend='nevergrad',
                   backend_version=ng.__version__, optimizer=optimizer, seed=seed, task=contract['task'],
                   task_version=task.version, input_contract=contract, input_contract_hash=digest(contract),
                   train=train, reference=reference,
                   evaluations_per_root=evaluations_per_root, max_evaluations=max_evaluations,
                   previous_source_cost=previous_cost, repair_verify_cost=contract['costs']['repair_verify'],
                   evaluations=0, source_cost=0)
    if sizing:
        receipt["sizing_started_unix"] = retained["sizing_started_unix"] if retained else time.time()
        if retained and "sizing_measurement" in retained:
            receipt["sizing_measurement"] = retained["sizing_measurement"]
    if targeted:
        # Solvers can choose their proposal rule from the full ask budget at initialization.
        horizon_with_continuation = evaluations_per_root + contract['budget'] // contract['costs']['repair_verify']
        continuation = contract.get('source_plan', {}).get('continue_at_equal_cost', True)
        horizon = horizon_with_continuation if continuation else evaluations_per_root
        if retained and not continuation and retained.get('train_solver_budget') == horizon_with_continuation:
            horizon = horizon_with_continuation
        receipt['train_solver_budget'] = horizon
        receipt['continuation_roots'] = []
    out.mkdir(parents=True, exist_ok=resume)
    data = {'train': [], 'reference': []}
    accepted = set()
    ledger_path = out / 'evaluations.jsonl'
    if resume:
        from agenticdd.source_recovery import restore
        ledger_hash = restore(out, receipt, loss_for(contract['invalid_reward']))
    else:
        ledger_hash = hashlib.sha256()
    previous_calls = receipt['evaluations']
    visited = 0
    try:
        _save(out / 'source.json', receipt)
        with ledger_path.open('ab' if resume else 'xb') as ledger, ledger_path.open('rb') as prior:
            history = map(json.loads, islice(prior, previous_calls))
            for split, count in (('train', train), ('reference', reference)):
                index = 0
                if sizing and split == "train" and "sizing_measurement" in receipt:
                    count = receipt["sizing_measurement"]["selected_train"]
                while len(data[split]) < count:
                    if sizing and time.time() - receipt["sizing_started_unix"] >= source_sizing.allocation(sizing):
                        raise ValueError("Source physical allocation exhausted before completing the two splits")
                    if visited + evaluations_per_root > max_evaluations:
                        raise ValueError(f'Source evaluation budget exhausted before filling the {split} split')
                    root_id, winner, context = _root_winner(ng, task, contract,
                                                   split, index, evaluations_per_root, receipt, out, ledger, ledger_hash, history)
                    index += 1
                    visited += evaluations_per_root
                    if winner is not None and winner['key'] not in accepted:
                        if split == 'train' and 'continuation_roots' in receipt:
                            receipt['continuation_roots'].append(context)
                        accepted.add(winner['key'])
                        data[split].append({'root': root_id, 'object': winner['object']})
                    if sizing and split == "train" and index == sizing["pilot_roots"] and "sizing_measurement" not in receipt:
                        receipt["sizing_measurement"] = source_sizing.choose(contract["source_plan"],
                            attempted_roots=index, distinct_roots=len(accepted),
                            elapsed_seconds=time.time() - receipt["sizing_started_unix"])
                        count = receipt["sizing_measurement"]["selected_train"]
                        _save(out / 'source.json', receipt)

            if visited != receipt['evaluations']:
                raise ValueError('Source acquisition replay did not consume the complete ledger')

        if 'train_solver_budget' in receipt:
            receipt['public_candidates'] = _public_representatives(out / 'evaluations.jsonl', contract)
        receipt.update(status='complete', data_hash=digest(data), ledger_sha256=ledger_hash.hexdigest())
        output_contract = dict(contract, source_cost=previous_cost + receipt['source_cost'],
                               source_data_hash=receipt['data_hash'], source_receipt_hash=digest(receipt))
        _save(out / 'data.json', data)
        _save(out / 'contract.json', output_contract)
        # A complete, matching receipt is the last publication step. An
        # interrupted writer cannot hand off a partially published bundle.
        _save(out / 'source.json', receipt)
    except BaseException as error:
        for filename in ('data.json', 'contract.json'):
            (out / filename).unlink(missing_ok=True)
        receipt.update(status='failed', error=f'{type(error).__name__}: {error}', ledger_sha256=ledger_hash.hexdigest())
        _save(out / 'source.json', receipt)
        raise
    return {name: str(out / (name + '.json')) for name in ('contract', 'data', 'source')}


def validate_source(contract, data_hash, task, receipt, *, reusing_previous_source):
    """Bind the acquired data to their generating contract before admitting them."""
    if (not isinstance(receipt, dict) or digest(receipt) != contract['source_receipt_hash']
            or receipt.get('status') != 'complete' or receipt.get('data_hash') != data_hash
            or receipt.get('task') != contract['task'] or receipt.get('task_version') != task.version):
        raise ValueError('Expected the completed simulator receipt for these data and task')
    original = receipt.get('input_contract')
    if not isinstance(original, dict) or digest(original) != receipt.get('input_contract_hash'):
        raise ValueError('The simulator receipt does not identify its original input contract')
    previous_cost = original.get('source_cost', 0)
    tariff = original['costs']['repair_verify']
    generated_cost = receipt['evaluations'] * tariff
    spent = previous_cost + generated_cost
    if (previous_cost != receipt['previous_source_cost'] or tariff != receipt['repair_verify_cost']
            or generated_cost != receipt['source_cost'] or spent != contract.get('source_cost')):
        raise ValueError('Registered source cost differs from the charged simulator receipt')
    if reusing_previous_source:
        # A registered revision can change its quality bar and budget. The
        # retained population must still correspond to the same source law.
        source_fields = ('task', 'objective', 'verifier', 'equivalence', 'hard_constraints',
                         'repair', 'constraints', 'invalid_reward')
        if (any(original[name] != contract[name] for name in source_fields)
                or original.get('source_plan') != contract.get('source_plan')
                or tariff != contract['costs']['repair_verify']):
            raise ValueError('Revised source definition differs from the simulator input contract')
    else:
        published = dict(original, source_cost=spent, source_data_hash=data_hash,
                         source_receipt_hash=digest(receipt))
        if digest(published) != digest(contract):
            raise ValueError('Registered contract differs from the published simulator contract')


class SourceReceipt(dict):
    """The authenticated on-disk oracle ledger accompanies the published JSON receipt."""


def read_receipt(data_path, contract):
    """Verify the saved ledger on file-based intake, without calling the simulator."""
    if 'source_receipt_hash' not in contract:
        return None
    directory = Path(data_path).parent
    receipt = SourceReceipt(json.loads((directory / 'source.json').read_text()))
    receipt.ledger_path = directory / "evaluations.jsonl"
    if digest(receipt) != contract['source_receipt_hash'] or receipt.get('status') != 'complete':
        raise ValueError('The simulator source receipt differs from the completed contracted receipt')
    ledger_hash = hashlib.sha256()
    evaluations = 0
    with (directory / 'evaluations.jsonl').open('rb') as ledger:
        for line in ledger:
            ledger_hash.update(line)
            evaluations += 1
    if ledger_hash.hexdigest() != receipt['ledger_sha256'] or evaluations != receipt['evaluations']:
        raise ValueError('The simulator evaluation ledger differs from its receipt')
    if 'public_candidates' in receipt and receipt['public_candidates'] != _public_representatives(
            directory / 'evaluations.jsonl', receipt['input_contract']):
        raise ValueError('Public acquisition evidence differs from the original split ledger')
    return receipt
