"""Recover the append-only source ledger without repeating a reserved oracle call."""
import hashlib
import json

from agenticdd.contract import encoded


def restore(directory, initial, invalid_loss):
    """Authenticate the durable prefix and resolve the only possibly incomplete final row."""
    receipt_path = directory / 'source.json'
    ledger_path = directory / 'evaluations.jsonl'
    previous_hash = hashlib.sha256()
    if not receipt_path.exists():
        if set(p.name for p in directory.iterdir()) - {'source.tmp'}:
            raise ValueError('Source acquisition has evidence but no reservation receipt')
        return previous_hash
    reserved = json.loads(receipt_path.read_text())
    if reserved.get('status') != 'running':
        raise ValueError(f"Source acquisition is {reserved.get('status')}: {reserved.get('error', '')}")
    for key, value in initial.items():
        if key not in ('evaluations', 'source_cost', 'continuation_roots') and reserved.get(key) != value:
            raise ValueError('Source recovery requires the original contract, optimizer version and evaluation plan')
    calls = reserved['evaluations']
    if (type(calls) is not int or not 0 <= calls <= initial['max_evaluations']
            or reserved['source_cost'] != calls * initial['repair_verify_cost']):
        raise ValueError('Reserved source costs disagree with the original cap or tariff')
    pending = reserved.get('pending')
    complete = calls - int(pending is not None)
    if complete < 0 or (complete and not ledger_path.is_file()):
        raise ValueError('A previously observed source prefix is missing')
    ledger_path.touch(exist_ok=True)
    with ledger_path.open('r+b') as ledger:
        for _ in range(complete):
            line = ledger.readline()
            if not line.endswith(b'\n'):
                raise ValueError('A previously observed source prefix is incomplete')
            previous_hash.update(line)
        if 'ledger_sha256' in reserved and reserved['ledger_sha256'] != previous_hash.hexdigest():
            raise ValueError('Previously observed source prefix differs from its reserved digest')
        boundary = ledger.tell()
        tail = ledger.read()
        if pending is None and tail:
            raise ValueError('Source ledger contains an unreserved observation')
        if pending is not None:
            if b'\n' in tail:
                if tail.count(b'\n') != 1 or not tail.endswith(b'\n'):
                    raise ValueError('Source ledger extends beyond its final reservation')
                observed = json.loads(tail)
                if any(observed.get(k) != v for k, v in pending.items()):
                    raise ValueError('Final source observation differs from its reservation')
            else:
                # Its cost was reserved before repair. The result was never durably observed.
                # Complete the optimizer step with the contracted failure loss and no witness.
                observed = dict(pending, disposition='interrupted', admissible=False, loss=invalid_loss,
                                valid=False, score=initial['input_contract']['invalid_reward'],
                                object=None, key=None, witness=None)
                tail = encoded(observed) + b'\n'
                ledger.seek(boundary)
                ledger.truncate()
                ledger.write(tail)
            previous_hash.update(tail)
    initial.update(evaluations=calls, source_cost=reserved['source_cost'], ledger_sha256=previous_hash.hexdigest())
    return previous_hash
