"""The version field of a contract.

A contract written for this release says ``"agenticdd": 1``. Inside the host the
engines are told apart by ``discovery_protocol``; version 1 is engine 6.
"""

ENGINE_OF_VERSION = {1: 6}


def translate(contract):
    """Return the contract as the host reads it. A contract without the field is returned unchanged."""
    if not isinstance(contract, dict) or "agenticdd" not in contract:
        return contract
    if "discovery_protocol" in contract:
        raise ValueError('a contract gives "agenticdd" or "discovery_protocol", not both')
    version = contract["agenticdd"]
    if type(version) is not int or version not in ENGINE_OF_VERSION:
        supported = ", ".join(str(v) for v in sorted(ENGINE_OF_VERSION))
        raise ValueError(f'unsupported contract version "agenticdd": {version!r}; this release reads version {supported}')
    out = {k: v for k, v in contract.items() if k != "agenticdd"}
    return {"discovery_protocol": ENGINE_OF_VERSION[version], **out}
