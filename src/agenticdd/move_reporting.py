"""Report what a settled move pair measured, using only its saved receipts."""

from agenticdd.contract import digest, encoded


def raw_matches_repaired(draw):
    """Compare decoded objects, before any pagination or verifier normalization."""
    if "proposed_object" in draw and "repaired" in draw:
        return encoded(draw["proposed_object"]) == encoded(draw["repaired"])
    return None


def verified_move_report(result):
    control = result["control"].get("utility")
    proposal = result["proposal"].get("utility")
    difference = result["paired_gain_difference"] if result["complete"] else None
    phase = "Final" if result["complete"] else "Recorded"
    control_value = "unobserved" if control is None else control
    proposal_value = "unobserved" if proposal is None else proposal
    statement = (
        f"{phase} utility after repair and verification was {control_value} for the current recipe "
        f"and {proposal_value} for the proposed move."
    )
    if result["complete"]:
        statement += f" The proposal minus control difference in utility gains was {difference}."
    else:
        statement += " The pair was incomplete."

    witness = None
    certificates = result["proposal"].get("certificates", [])
    if certificates:
        certificate = certificates[-1]
        index = certificate["index"]
        row = next((r for r in result["proposal"]["receipts"] if r["index"] == index), None)
        if (row is None or digest(row) != certificate["receipt_hash"]
                or not row["valid"] or not row["admissible"] or "failure" in row
                or encoded(row["verified_score"]) != encoded(certificate["verified_score"])):
            raise ValueError("The proposal certificate does not match its saved draw")
        same = raw_matches_repaired(row)
        witness = {key: certificate[key] for key in ("index", "verified_score", "receipt_hash")}
        witness["raw_matches_repaired"] = same
        statement += f" The repaired object at proposal draw index {index} had verified score {row['verified_score']}."
        if same is False:
            statement += " The raw proposed object differed from the repaired object on that draw."
        elif same is True:
            statement += " The raw proposed object and the repaired object were identical on that draw."
    statement += " This pair did not measure a separate gain for the raw move before repair."
    return {
        "request_id": result["request_id"], "complete": result["complete"],
        "control_utility": control, "proposal_utility": proposal, "paired_gain_difference": difference,
        "raw_gain": None, "proposal_certificate": witness, "statement": statement,
    }
