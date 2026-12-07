"""Mathematical certificates for explicitly targeted campaigns, separate from cost comparisons."""
from copy import deepcopy
import json

from agenticdd import capture_statistics, stages
from agenticdd.contract import digest, encoded, score_value, seed_for


def enabled(contract):
    return 'target' in contract.get('terminal_utility', {})


def any_public_hit(contract):
    return contract.get('terminal_utility', {}).get('stop_scope') == 'any_public_hit'


def designated_arm(contract):
    return contract['terminal_utility']['arm'] if enabled(contract) else 'nft'


def value(state):
    kind = state['contract']['terminal_utility']['kind']
    if kind == 'new_classes':
        return len(state.get('certified_classes', {}))
    if kind == 'first_witness':
        return int(bool(state['certificates']))
    return state.get('certified_best')


def reached(state):
    current = value(state)
    return current is not None and score_value(current) >= score_value(state['contract']['terminal_utility']['target'])


def source_keys(state):
    return {r['key'] for split in state['data'].values() for r in split}


def source_candidates(contract, training, receipt):
    """Bind the optimizer's original observation before its retained copy when public hits can stop."""
    public = any_public_hit(contract)
    retained = ((dict(stage='source', arm='source', offset=i), row) for i, row in enumerate(training))
    if not public:
        yield from retained
    rows = receipt.get('public_candidates', []) if receipt else []
    indices = sorted(range(len(rows)), key=lambda i: (rows[i]['root_index'], rows[i]['step'])) if public else range(len(rows))
    for i in indices:
        row = rows[i]
        if row['split'] != 'train':
            raise ValueError('Held-out acquisition evidence cannot enter the public campaign')
        origin = dict(stage='acquisition', arm='nevergrad_source', offset=i)
        if public:
            origin.update({k: row[k] for k in ('root', 'step', 'repair_seed')})
        yield origin, row
    if public:
        yield from retained


def consider(state, task, row, origin, known, constraints=None, *, available=None):
    """Issue one certificate for an improvement. Return the additional verifier charge."""
    contract = state['contract']
    if not stages.satisfies_constraints(task, row, contract, constraints):
        return 0
    spec = contract['terminal_utility']
    if spec['kind'] == 'best_score':
        incumbent = state.get('certified_best')
        if incumbent is not None and score_value(row['score']) <= score_value(incumbent):
            return 0
    else:
        if score_value(row['score']) < score_value(contract['quality_bar']):
            return 0
        if spec['kind'] == 'new_classes':
            if row['key'] in known or row['key'] in state.get('certified_classes', {}):
                return 0
        elif state['certificates']:
            return 0
    if available is not None and available < contract['costs']['verify']:
        raise ValueError('Budget cannot cover source certification')
    checked = stages.verified(task, deepcopy(row['object']), contract['invalid_reward'])
    if any(checked[k] != row[k] for k in checked):
        raise ValueError('Independent mathematical certificate check disagreed')
    if spec['kind'] == 'new_classes':
        state.setdefault('certified_classes', {})[row['key']] = len(state['certificates'])
    state['certified_best'] = checked['score'] if state.get('certified_best') is None else max(
        state['certified_best'], checked['score'], key=score_value)
    state['certificates'].append(dict(schema='agenticdd.witness.v1', contract=state['contract_hash'],
        contract_version=contract['version'], revision=(state.get('pending') or {}).get('revision', -1),
        **origin, **checked))
    return contract['costs']['verify']


def settle(state, first, event, public_hit=None):
    """Attribute discoveries at their committed block boundary (including certification work)."""
    for certificate in state['certificates'][first:]:
        certificate['cost'] = state['spent']
    if public_hit is not None or (not any_public_hit(state['contract']) and reached(state)):
        event['stage_outcome'] = event['outcome']
        event['outcome'] = state['phase'] = 'target_reached'
        event['stop_reason'] = dict(reason='target_reached', stage=event['action'],
                                    target=state['contract']['terminal_utility']['target'])
        if public_hit is not None:
            event['stop_reason'].update(public_hit)
        state['stop_reason'] = event['stop_reason']


def certificates_for(state, arm):
    from agenticdd.contract import campaign_arms
    if arm == 'campaign':
        return state['certificates']
    if arm == 'snapshot' and any_public_hit(state['contract']):
        return state.get('snapshot_certificates', [])
    if arm == 'nevergrad' and 'nevergrad' in state:
        return state['nevergrad']['certificates']
    if enabled(state['contract']) and arm in campaign_arms(state['contract']):
        if arm == state['contract']['terminal_utility']['arm'] or not state['arms']:
            return state['certificates']
        return state['arms'][arm]['endpoint']['certificates']
    raise ValueError('No such certificate ledger in this campaign')


def report_certificate(state):
    """Keep the public stop witness, or the best certificate on the campaign ledger."""
    stop = state.get('stop_reason') or {}
    if 'certificate_index' in stop:
        ledger, index = stop['ledger'], stop['certificate_index']
        certificate = certificates_for(state, ledger)[index]
    elif state['certificates']:
        ledger = 'campaign'
        index, certificate = max(enumerate(state['certificates']), key=lambda row: score_value(row[1]['score']))
    else:
        return None
    fields = ('score', 'arm', 'stage', 'revision', 'offset', 'root', 'step', 'trial_id', 'iteration', 'group', 'occurrence')
    result = {key: certificate[key] for key in fields if key in certificate}
    result.update(ledger=ledger, certificate_index=index, certificate_sha256=digest(certificate))
    witness = {key: certificate[key] for key in ('key', 'object', 'witness') if key in certificate}
    if len(encoded(witness)) <= 2048:
        result.update(witness)
    return result


def hit_score(contract, score):
    endpoint = contract['terminal_utility']
    threshold = endpoint['target'] if endpoint['kind'] == 'best_score' else contract['quality_bar']
    return score_value(score) >= score_value(threshold)


def check_public_hit(state, event, result, *, available):
    """Choose one public receipt in the settled block and obtain an independent mathematical verdict."""
    contract = state['contract']
    if not any_public_hit(contract):
        return None
    if not state.get('admission'):
        raise ValueError('Public-hit verification requires bundled or signed admission')
    revision = -1 if event['action'] == 'create' else event['revision']
    ledgers = ['campaign', *(name for name, arm in state['arms'].items() if 'endpoint' in arm)]
    if result is not None:
        for offset, row in enumerate(result['receipts']):
            if row['admissible'] and hit_score(contract, row['verified_score']):
                state.setdefault('snapshot_certificates', []).append(dict(
                    schema='agenticdd.witness.v1', contract=state['contract_hash'],
                    contract_version=contract['version'], revision=revision, stage='snapshot', arm='snapshot',
                    offset=offset, trial_id=event['id'], snapshot_hash=event['context']['snapshot_hash'],
                    recipe_hash=digest(event['effective_recipe']), receipt_hash=digest(row), valid=row['valid'],
                    object=row['object'], key=row['key'], witness=row['witness'], score=row['verified_score']))
                ledgers.append('snapshot')
                break
    if 'nevergrad' in state:
        ledgers.append('nevergrad')
    for ledger in ledgers:
        for index, cert in enumerate(certificates_for(state, ledger)):
            if cert['revision'] != revision or not hit_score(contract, cert['score']):
                continue
            if available < contract['costs']['verify']:
                raise ValueError('Budget cannot cover independent public-hit verification')
            independent_membership(state, cert, [])
            return dict(ledger=ledger, certificate_index=index, stage=cert['stage'], arm=cert['arm'],
                        verified_score=cert['score'], key=cert['key'], offset=cert['offset'])
    return None


def replay_snapshot(state, index, task):
    """Rebuild the winning frozen-trial receipt under the committed recipe and parent snapshot."""
    from agenticdd import development, local_actions

    cert = certificates_for(state, 'snapshot')[index]
    contract = state['contract']
    event = next((e for e in state['history'] if e.get('id') == cert['trial_id']), None)
    if event is None or event.get('mode') != 'snapshot' or event['action'] != 'search':
        raise ValueError('Missing committed snapshot trial')
    snapshot = state['development_snapshot']
    recipe = event['effective_recipe']
    offset = cert['offset']
    if (cert['schema'] != 'agenticdd.witness.v1' or cert['stage'] != 'snapshot' or cert['arm'] != 'snapshot'
            or cert['revision'] != event['revision'] or cert['contract_version'] != contract['version']
            or event['contract_hash'] != state['contract_hash'] or event['contract_version'] != contract['version']
            or cert['snapshot_hash'] != digest(snapshot) or cert['snapshot_hash'] != event['context']['snapshot_hash']
            or cert['recipe_hash'] != digest(recipe)
            or event['id'] != digest([state['contract_hash'], state['data_hash'], event['revision'],
                                      'snapshot', 'search', event['settings']])
            or type(offset) is not int or not 0 <= offset < len(event['result']['receipts'])):
        raise ValueError('Snapshot certificate differs from its trial commitment')
    row = event['result']['receipts'][offset]
    if digest(row) != cert['receipt_hash']:
        raise ValueError('Snapshot witness receipt has changed')
    constraints = row.get('sampler_constraints', contract['constraints'])
    if snapshot['strategy'] == development.FrozenParentStrategy.version:
        sampler = development.frozen_sampler(recipe, snapshot['sampler'], contract)
        parents = snapshot['parents']
        parent = parents[seed_for(contract, 'development-parent', offset // recipe.get('group_size', 1)) % len(parents)]
        rs = seed_for(contract, 'development-repair', offset)
        if (row['seed'] != seed_for(contract, 'development-draw', offset) or row['repair_seed'] != rs
                or row['parent_key'] != parent['key'] or constraints != sampler.get('constraints', contract['constraints'])):
            raise ValueError('Snapshot draw differs from its registered parent, seeds or constraints')
        choice = recipe.get('local_action', 'default') if 'local_actions' in contract else None
        checked = stages.repaired(task, contract, row['raw'], rs, retain_input=True,
                                  parent=parent['object'], local_action=choice)
        if checked['repaired_input'] != row['repaired'] or (choice is not None and (
                row['move_output'] != checked['move_output'] or row['local_action'] != choice
                or row['local_action_cost'] != local_actions.option(contract, choice)['cost'])):
            raise ValueError('Snapshot repair differs from the committed input')
    else:
        checked = stages.verified(task, row['repaired'], contract['invalid_reward'])
    if constraints not in contract.get('constraint_options', [contract['constraints']]):
        raise ValueError('Snapshot receipt uses unregistered constraints')
    if (not stages.satisfies_constraints(task, checked, contract, constraints) or not row['admissible']
            or not hit_score(contract, checked['score'])
            or any(checked[k] != cert[k] or checked[k] != row[v] for k, v in (
                ('key', 'key'), ('score', 'verified_score'), ('valid', 'valid'), ('object', 'object'),
                ('witness', 'witness')))):
        raise ValueError('Snapshot receipt disagrees with certified witness or target')
    charge = state['source_charge']
    for committed in state['history']:
        if committed['action'] != 'create':
            charge += committed.get('charged', committed.get('reserved', 0))
        if committed is event:
            break
    if cert['cost'] != charge or event['public_verification_charge'] != contract['costs']['verify']:
        raise ValueError('Snapshot certificate cost differs from the settled ledger')
    independent_membership(state, checked, [])
    return dict(verified=True, index=index, **cert)


def replay(state, db, index, task, *, ledger_arm='campaign'):
    certificates = certificates_for(state, ledger_arm)
    cert = certificates[index]
    contract = state['contract']
    origin = cert['stage']
    if cert.get('schema') != 'agenticdd.witness.v1' or cert.get('contract_version') != contract['version']:
        raise ValueError('Certificate schema or contract version differs')
    offset = cert['offset']
    if type(offset) is not int or offset < 0:
        raise ValueError('Invalid certificate offset')
    if origin in ('source', 'baseline') and cert['arm'] != origin:
        raise ValueError('Invalid source or baseline attribution')
    owner = contract['terminal_utility']['arm'] if ledger_arm == 'campaign' else ledger_arm
    if origin in ('search', 'capture') and cert['arm'] != owner:
        if origin != 'capture' or cert['arm'] != 'zero_field':
            raise ValueError('Certificate belongs to a different arm')
    source = {split: [dict(root=r['root'], object=r['repaired_input']) for r in rows]
              for split, rows in state['data'].items()}
    if digest(source) != state['data_hash']:
        raise ValueError('Source no longer matches the registered data')
    row, checked, constraints = _replay_origin(state, cert, db, task)
    witness = stages.verified(task, cert['object'], contract['invalid_reward'])
    if any(witness[k] != cert[k] or checked[k] != cert[k] for k in witness):
        raise ValueError('Certificate disagrees with originating object or independent verifier')
    if not stages.satisfies_constraints(task, checked, contract, constraints):
        raise ValueError('Certificate violates contracted constraints')
    kind = contract['terminal_utility']['kind']
    if kind != 'best_score' and score_value(checked['score']) < score_value(contract['quality_bar']):
        raise ValueError('Witness falls below the signed bar')
    if kind == 'new_classes' and cert['key'] in {stages.verified(task, r['object'], contract['invalid_reward'])['key']
                                                for rows in source.values() for r in rows}:
        raise ValueError('Witness class already in registered source')
    previous = certificates[:index]
    independent_membership(state, checked, previous)
    if ((kind == 'first_witness' and previous)
            or (kind == 'new_classes' and any(r['key'] == cert['key'] for r in previous))
            or (kind == 'best_score' and any(score_value(r['score']) >= score_value(cert['score']) for r in previous))):
        raise ValueError('Certificate does not improve the prior public result')
    _check_charge(state, cert, row, previous, ledger_arm)
    return dict(verified=True, index=index, **cert)


def _replay_origin(state, cert, db, task):
    """Locate the originally charged draw and reproduce its verified object."""
    contract = state['contract']
    constraints = contract['constraints']
    origin, offset = cert['stage'], cert['offset']
    if origin == 'source':
        if cert['revision'] != -1:
            raise ValueError('Source certificate must be bound to campaign creation')
        row = state['data']['train'][offset]
        checked = stages.verified(task, row['repaired_input'], contract['invalid_reward'])
        checked['repaired_input'] = row['repaired_input']
    else:
        if origin == 'acquisition':
            from agenticdd.comparator import source_receipt
            acquisition = source_receipt(state)
            if cert['arm'] != 'nevergrad_source' or cert['revision'] != -1:
                raise ValueError('Invalid acquisition source attribution')
            row = acquisition['public_candidates'][offset]
            if row['split'] != 'train':
                raise ValueError('Source acquisition witness belongs to a sealed split')
            if any_public_hit(contract) and any(cert.get(k) != row[k] for k in ('root', 'step', 'repair_seed')):
                raise ValueError('Source acquisition attribution differs from its original optimizer observation')
            rs = seed_for(acquisition, row['root'], 'repair', row['step'])
        elif origin == 'baseline':
            row = state['baseline']['rows'][offset]
            if row['raw'] != task.random_start(seed_for(contract, 'baseline', offset)):
                raise ValueError('Baseline draw disagrees with its seed')
            rs = seed_for(contract, 'baseline-repair', offset)
        elif origin == 'capture':
            panel_index = cert['panel']
            if type(panel_index) is not int or not 0 <= panel_index < len(state['capture']):
                raise ValueError('Certificate names an invalid capture panel')
            panel = state['capture'][panel_index]
            stream = ()
            if capture_statistics.enabled(contract):
                # Failed workers consume statistical looks but produce no retained panel.
                events = [e for e in state['history'] if e['action'] == 'capture'
                          and e.get('mode', 'live') == 'live' and e.get('dispatched', True)
                          and e.get('outcome') not in ('failed', 'interrupted')]
                if panel_index >= len(events):
                    raise ValueError('Capture panel has no settled reservation')
                event = events[panel_index]
                entropy = event.get('capture_entropy')
                if (event['revision'] != cert['revision'] or event['settings'] != panel['settings']
                        or event.get('contract_hash') != state['contract_hash']
                        or not isinstance(entropy, str) or len(entropy) != 64
                        or any(ch not in '0123456789abcdef' for ch in entropy)
                        or panel.get('capture_entropy') != entropy):
                    raise ValueError('Capture panel disagrees with its reserved revision, stream or settings')
                stream = (entropy,)
            if cert['arm'] == 'zero_field':
                if 'checkpoint' in cert:
                    raise ValueError('Zero-field draw has no fitted checkpoint')
                rows = panel['zero_rows']
            else:
                checkpoint = panel['arm_checkpoints'][cert['arm']]
                if cert.get('checkpoint') != checkpoint:
                    raise ValueError('Certificate names the wrong generating checkpoint')
                rows = panel['by_policy'][checkpoint]['rows']
            row = rows[offset]
            constraints = panel['settings'].get('constraints', constraints)
            if row['seed'] != seed_for(contract, 'capture', panel['fit_round'], *stream, offset):
                raise ValueError('Capture draw seed differs from the reserved stream')
            rs = seed_for(contract, 'capture-repair', panel['fit_round'], *stream, offset)
        elif origin == 'search':
            from agenticdd.development import historical_constraints, live_constraints_at
            result = db.execute('SELECT body FROM actions WHERE arm=? ORDER BY id LIMIT 1 OFFSET ?',
                                (cert['arm'], offset)).fetchone()
            if result is None:
                raise ValueError('Missing certified action')
            row = json.loads(result[0])
            constraints = live_constraints_at(historical_constraints(state)[1], row)
            rs = seed_for(contract, 'repair', row['iteration'], row['group'], row['occurrence'])
        else:
            raise ValueError('Unknown certificate origin')
        if row['repair_seed'] != rs:
            raise ValueError('Repair seed disagrees with recorded stage')
        choice = None
        if origin == 'search' and 'local_actions' in contract:
            from agenticdd import local_actions
            event = next((e for e in state['history'] if e['revision'] == cert['revision']
                          and e['action'] == 'search' and e.get('mode', 'live') == 'live'), None)
            if event is None:
                raise ValueError('Missing live local action commitment')
            choice = event['settings'].get('local_action', 'default')
            if (row.get('local_action') != choice or type(row.get('local_action_cost')) is not int
                    or row['local_action_cost'] != local_actions.option(contract, choice)['cost']):
                raise ValueError('Saved local action or tariff differs from its committed recipe')
            parent = stages.verified(task, row['parent'], contract['invalid_reward'])
            if not parent['valid'] or (parent['key'], parent['score']) != (row['parent_key'], row['parent_score']):
                raise ValueError('Local action parent disagrees with its verified witness')
        checked = stages.repaired(task, contract, row['raw'], rs, retain_input=True,
                                  parent=row.get('parent'), local_action=choice)
        if choice is not None and checked['move_output'] != row.get('move_output'):
            raise ValueError('Local action output differs from replay')
        if checked['repaired_input'] != row['repaired_input']:
            raise ValueError('Certified input differs from replayed repair')
    if origin not in ('source', 'acquisition') and row.get('commit_revision') != cert['revision']:
        raise ValueError('Originating witness belongs to a different commitment')
    fields = {'valid': 'valid', 'key': 'key', 'witness': 'witness',
              'score': 'verified_score' if origin == 'search' else 'score',
              'object': 'repaired' if origin == 'search' else 'object'}
    if (origin != 'acquisition' and (row['contract_version'] != contract['version'] or row['contract_hash'] != state['contract_hash'])
            or any(checked[k] != row[v] for k, v in fields.items())):
        raise ValueError('Originating witness receipt disagrees with its verified repair')
    if origin == 'search' and row['seed'] != seed_for(contract, 'action', row['iteration'], row['group'], row['occurrence']):
        raise ValueError('Search draw seed differs from the signed stream')
    if origin == 'baseline' and row['seed'] != seed_for(contract, 'baseline', offset):
        raise ValueError('Baseline draw seed differs from the signed stream')
    return row, checked, constraints


def _check_charge(state, cert, row, previous, ledger_arm):
    """Reconstruct either joint campaign spend or the standalone comparison tariff."""
    contract = state['contract']
    origin = cert['stage']
    expected_cost = state['source_charge']
    if origin not in ('source', 'acquisition'):
        for event in state['history']:
            if event['action'] == 'create':
                continue
            expected_cost += event.get('charged', event.get('reserved', 0))
            if event['revision'] == cert['revision'] and event['action'] == origin and event.get('mode', 'live') == 'live':
                break
        else:
            raise ValueError('Certificate has no committed stage')
    if ledger_arm != 'campaign' and ledger_arm != contract['terminal_utility']['arm'] and origin in ('capture','search'):
        tuning = sum(e['result']['cost'] for e in state['history'] if e.get('mode') == 'snapshot'
                     and 'result' in e and e['revision'] < cert['revision'])
        verifier = contract['costs']['verify']
        if origin == 'search':
            expected_cost = row['cost'] + verifier + tuning
        else:
            already_issued = sum(r['revision'] == cert['revision'] and r['stage'] == 'capture' for r in previous)
            panel = state['capture'][cert['panel']]
            before = event['arm_costs_before'][ledger_arm]
            expected_cost = before + tuning + (1 + already_issued) * verifier + (
                2 * panel['capture_trials'] * stages.draw_cost(contract, panel['settings']))
    if cert['cost'] != expected_cost:
        raise ValueError('Certificate cost differs from the settled ledger')


def independent_membership(state, candidate, prior):
    """Authenticate the inputs to a signed class claim with the separately authored checker."""
    if not state.get('admission'):
        return
    from agenticdd.admission import independent_replay

    objects = {}

    def include(obj, row):
        expected = {key: row[key] for key in ('valid', 'score', 'key')}
        token = digest(obj)
        if token in objects and objects[token][1] != expected:
            raise ValueError('Independent checker received contradictory descriptions of one object')
        objects[token] = (obj, expected)

    include(candidate['object'], candidate)
    if 'repaired_input' in candidate:
        include(candidate['repaired_input'], candidate)
    if state['contract']['terminal_utility']['kind'] == 'new_classes':
        source = {}
        for split, rows in state['data'].items():
            source[split] = []
            for row in rows:
                obj = row['repaired_input']
                source[split].append(dict(root=row['root'], object=obj))
                include(obj, row)
        if digest(source) != state['data_hash']:
            raise ValueError('Registered source data changed')
        for earlier in prior:
            include(earlier['object'], earlier)

    items = list(objects.values())
    for i in range(0, len(items), 64):
        group = items[i:i + 64]
        verdicts = independent_replay(state['contract']['task'], state['admission']['installation'],
                                     [obj for obj, _ in group])
        if encoded(verdicts) != encoded([expected for _, expected in group]):
            raise ValueError('Independent checker disagrees with the witness or its class catalogue')


def frozen_gain(contract, snapshot, receipts):
    """Apply the signed objective to a trial copy, without advancing the campaign."""
    spec = contract['terminal_utility']
    current = snapshot['utility_before']
    valid = [row for row in receipts if row['admissible']]
    if spec['kind'] == 'best_score':
        start = score_value(current if current is not None else contract['invalid_reward'])
        end = max([start] + [score_value(row['verified_score']) for row in valid])
    else:
        start = current
        qualifying = {digest(row['key']) for row in valid
                      if score_value(row['verified_score']) >= score_value(contract['quality_bar'])}
        if spec['kind'] == 'new_classes':
            end = start + len(qualifying.difference(snapshot['known_class_hashes']))
        else:
            end = int(bool(start or qualifying))
    return dict(gain=float(end - start), target_reached=bool(valid or current is not None) and end >= score_value(spec['target']))
