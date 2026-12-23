"""Let a coding agent (Claude Code, Codex, ...) play Marvin.

A campaign created with ``--model NAME`` and without ``--provider`` does not call a
model itself: the host hands out each request and waits for a reply. This module is
the small command an agent uses for that exchange, so that it never has to build
request identifiers or packets by hand.

    agenticdd-marvin ROOT next              what the host sent since your last reply
    agenticdd-marvin ROOT reply FILE.json   send your reply, then show the host's answer
    agenticdd-marvin ROOT wait              keep waiting while the host still executes your call
    agenticdd-marvin ROOT again             show the whole current request once more
    agenticdd-marvin ROOT answer "TEXT"     the mathematician's answer to a question of Marvin's
    agenticdd-marvin ROOT summary           after the end: state, best per stage, the report, the figures

A reply file is JSON: {"content": "<reasoning or report>", "tool_calls": [{"name": ..., "arguments": {...}}]}.
Everything the host sends is also saved under ``ROOT.agent/``, complete, so that a
long message can be read from the file when the terminal cuts it.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SHOWN_CHARS = 12000  # longer messages are printed up to here and saved complete
WAIT_SECONDS = 540  # one call waits at most this long, below the usual shell limit of agents


def _home(root):
    home = Path(str(Path(root).resolve()) + ".agent")
    (home / "inbox").mkdir(parents=True, exist_ok=True)
    return home


def _cli(*args):
    p = subprocess.run([sys.executable, "-m", "agenticdd", *map(str, args)], capture_output=True, text=True)
    out = p.stdout.strip()
    try:
        return json.loads(out[out.index("{"):])
    except ValueError:
        return {"error": (p.stderr or out)[-3000:]}


def _state(home):
    path = home / "state.json"
    return json.loads(path.read_text()) if path.is_file() else {"shown": 0, "first": True, "turn": 0, "pending": None}


def _save(home, state):
    (home / "state.json").write_text(json.dumps(state))


def _log(home, kind, payload):
    with open(home / "transcript.jsonl", "a") as f:
        f.write(json.dumps({"t": time.time(), "kind": kind, **payload}) + "\n")


def _alive(pid):
    """A finished child stays in the process table until its parent collects it; that is not running."""
    try:
        os.waitpid(pid, os.WNOHANG)
    except OSError:
        pass
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file():  # Linux: a zombie still answers kill(0)
        return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    return True


def _me():
    """This command as it can be run from a fresh shell: the installed script by its full path, else the module form."""
    started = Path(sys.argv[0])
    if started.name.startswith("agenticdd-marvin") and started.is_file():
        return str(started.resolve())
    return f"{sys.executable} -m agenticdd.agent_bridge"


NEXT = {
    "reply": "write Marvin's reply to a JSON file and run: {me} {root} reply FILE.json",
    "wait": "run: {me} {root} wait",
    "next": "run: {me} {root} next",
    "answer": "ask your user the question above, then run: {me} {root} answer \"THEIR ANSWER\"",
    "summary": "run: {me} {root} summary",
    "report": "the campaign has ended; tell your user what the summary above shows. No further channel command",
    "stop": "show the message above to your user and stop; do not retry in a loop",
}


def _next(root, action):
    """The last line of every output: what the agent does next. It never has to guess, idle or end its turn."""
    print(f"NEXT: {action}   ({NEXT[action].format(root=root, me=_me())})")


def _pause(root):
    state = _cli("inspect", root)
    return state.get("pause") if isinstance(state, dict) else None


def _problem_changed(root):
    """A sentence if the campaign's problem is a frozen own problem whose files have changed."""
    try:
        from agenticdd import problem_tools
        from agenticdd.core import runtime

        with runtime._connect(root) as db:
            name = runtime._read(db)["contract"]["design_type"]["name"]
        return problem_tools.changed(name)
    except Exception:
        return None


def show(root, again=False):
    home = _home(root)
    st = _state(home)
    request = _cli("request", root)
    if "error" in request:
        pause = _pause(root)
        if pause:
            print("PAUSED: Marvin (you) asked the mathematician a question. Put it to your user now, in your own words,\n"
                  "with the evidence and the default, and pass the answer on with:\n"
                  f"    {_me()} {root} answer \"<the user's answer>\"\n\n"
                  + json.dumps({k: pause.get(k) for k in ("question", "evidence", "default_if_no_answer", "payload")}, indent=1))
            return _next(root, "answer")
        session = _cli("status", root)
        if "no model turn available" in request["error"] and isinstance(session, dict) and "status" in session:
            if session["status"] == "completed":
                print("The host accepted your final report. The campaign has ended; there is nothing more to send.\n"
                      "Now give your user the summary that your instructions ask for.")
            else:
                print(f"The session has ended without an accepted report (status: {session['status']}, "
                      f"reason: {session.get('search_stop_reason')}). There is nothing more to send.")
            return _next(root, "summary")
        print("HOST ERROR:\n" + request["error"])
        return _next(root, "stop")
    if "request_id" not in request:
        print("NO REQUEST PENDING. Session status:\n" + json.dumps(request)[:3000])
        return _next(root, "wait")
    messages = request["messages"]
    if st["first"] or again:
        (home / "system.md").write_text(request["system"])
        (home / "tools.json").write_text(json.dumps(request["tools"], indent=1))
        print("Before your first reply, read these two files completely:\n"
              f"    {home / 'system.md'}    Marvin's instructions (the system prompt)\n"
              f"    {home / 'tools.json'}   the tools you may call, with their argument schemas")
        st["first"] = False
    start = 0 if again else (st["shown"] if st["shown"] <= len(messages) else 0)
    if start == 0 and st["shown"] and not again:
        print("(the host shortened the conversation; this is its current form)")
    print(f"\n=== HOST MESSAGES (turn {request.get('step')}, stage {request.get('phase')}) ===")
    for index, message in enumerate(messages[start:], start):
        if message["role"] == "assistant":
            continue
        tag = message["role"] + (f" [{message.get('tool_name')}]" if message.get("tool_name") else "")
        body = message["content"] if isinstance(message["content"], str) else json.dumps(message["content"])
        if len(body) > SHOWN_CHARS:
            path = home / "inbox" / f"turn-{st['turn']:03d}-message-{index:03d}.txt"
            path.write_text(body)
            body = body[:SHOWN_CHARS] + f"\n... [cut here; the complete message of {len(body)} characters is in {path}: read it]"
        print(f"--- {tag} ---\n{body}")
    print("\nlimits: " + json.dumps(request.get("limits")))
    st.update(shown=len(messages), request_id=request["request_id"])
    _save(home, st)
    _next(root, "reply")


def wait(root, seconds=WAIT_SECONDS):
    home = _home(root)
    end = time.time() + seconds
    while time.time() < end:
        st = _state(home)
        if not st.get("pending"):
            break
        if not _alive(st["pending"]):
            st["pending"] = None
            _save(home, st)
            break
        time.sleep(2)
    st = _state(home)
    if st.get("pending"):
        print(f"STILL RUNNING: the host is still executing your last call. Run `{_me()} {root} wait` again.")
        return _next(root, "wait")
    error = (home / "respond.err").read_text().strip() if (home / "respond.err").is_file() else ""
    if "Traceback" in error or "error:" in error.lower():
        print("THE HOST REFUSED YOUR REPLY (nothing was executed unless a tool result below says so):\n" + error[-2500:])
    show(root)


def reply(root, path):
    home = _home(root)
    st = _state(home)
    if st.get("pending") and _alive(st["pending"]):
        print(f"Your previous reply is still being processed. Run `{_me()} {root} wait`.")
        return _next(root, "wait")
    if "request_id" not in st:
        print(f"Run `{_me()} {root} next` first.")
        return _next(root, "next")
    try:
        answer = json.loads(Path(path).read_text())
        calls = [{"id": f"call_{st['turn']}_{i}", "name": c["name"], "arguments": c.get("arguments", {})}
                 for i, c in enumerate(answer.get("tool_calls") or [])]
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Could not read {path} as a reply ({error}). Expected: "
              '{"content": "...", "tool_calls": [{"name": "...", "arguments": {...}}]}')
        return _next(root, "reply")
    stale = _problem_changed(root)
    if stale:
        print(stale)
        return _next(root, "stop")
    packet = {"request_id": st["request_id"], "response": {"content": str(answer.get("content", "")), "tool_calls": calls}}
    (home / "packet.json").write_text(json.dumps(packet))
    _log(home, "reply", {"turn": st["turn"], "content": packet["response"]["content"], "tool_calls": calls})
    with open(home / "respond.out", "w") as out, open(home / "respond.err", "w") as err:
        process = subprocess.Popen([sys.executable, "-m", "agenticdd", "respond", str(root), str(home / "packet.json")],
                                   stdout=out, stderr=err, start_new_session=True)
    st.update(pending=process.pid, turn=st["turn"] + 1)
    _save(home, st)
    wait(root)


def answer(root, text):
    result = _cli("steer", root, text)
    if "error" in result:
        print("The answer was not delivered:\n" + result["error"])
        return _next(root, "stop")
    _log(_home(root), "answer", {"text": text})
    print("Answer delivered.")
    show(root)


STAGE_NAMES = {"prior": "prior designs", "pilot": "random designs (pilot)", "acquire": "data stage", "screen": "radius sweep",
               "capture": "capture", "group_probe": "group probe", "live": "FlowTTD"}


def _display(root):
    """The unit in which the problem shows its reward, if it names one."""
    try:
        from agenticdd.core import runtime

        with runtime._connect(root) as db:
            return getattr(runtime._task(runtime._read(db)), "reward_display", None)
    except Exception:
        return None


def summary(root):
    """The end of a campaign in plain numbers: state, best per stage, Marvin's report, the figures."""
    campaign, session = _cli("inspect", root), _cli("status", root)
    if "error" in campaign:
        print("HOST ERROR:\n" + campaign["error"])
        return _next(root, "stop")
    display = campaign.get("reward_display") or _display(root)
    print(f"Campaign state: {campaign.get('phase')} (reason: {campaign.get('stop_reason')}); "
          f"clock {campaign.get('elapsed_seconds', 0):.0f} s; Marvin's turns: {session.get('n_steps')}")
    capacity = campaign.get("final_check_capacity")
    if capacity is not None:
        print(f"The current reserve allows up to {capacity} final checks.")
    checked = campaign.get("exact")
    numerical = str((display or {}).get("label", "")).endswith("(numerical)")
    if checked:
        from agenticdd.contract import score_value

        def shown_score(score):
            if display and display.get("divide_by"):
                value = float(score_value(score)) / display["divide_by"]
                return f"{score} ({value:.6g} {display['label']})"
            return str(score)

        top = checked.get("best")
        numerical = campaign.get("fast_numerical", numerical)
        label = "computed value" if numerical else "exact value"
        print("\nIndependent checks. "
              + (f"Best confirmed design among those checked has {label} {shown_score(top['exact'])} "
                 f"(fast reward {shown_score(top['fast'])})" if top else "No design is confirmed yet")
              + f". {checked['confirmed']} confirmed, {checked['refuted']} refuted"
              + (f". Largest shortfall {checked['largest_shortfall']}" if checked.get("refuted") and "largest_shortfall" in checked else "")
              + (". Further checks are owed" if checked.get("owed") else "") + ".")
        print("\nBest fast reward of each stage, as the backend recorded it")
    else:
        print("\nBest verified reward of each stage, as the host recorded it:")
    best = campaign.get("best_by_stage", {})
    for stage in [k for k in STAGE_NAMES if k in best] + [k for k in best if k not in STAGE_NAMES]:
        if checked:
            print(f"  {STAGE_NAMES.get(stage, stage):<24} {shown_score(best[stage]['score'])}")
            continue
        reward = int(best[stage]["score"])
        shown = f"   = {display['label']} {reward / display['divide_by']:.6g}" if display and display.get("divide_by") else ""
        print(f"  {STAGE_NAMES.get(stage, stage):<24} {reward}{shown}")
    if numerical:
        print("  The reward of this problem is numerical: computed in floating point and rounded. "
              "These values are computed, not certified.")
    warning = campaign.get("report_warning") or session.get("report_warning")
    if warning:
        print(warning)
    report = "" if warning else session.get("final_message") or ""
    print("\nMarvin's final report" + (" (accepted by the host):\n" if session.get("status") == "completed" else " (not accepted yet):\n")
          + (report or "(none)"))
    if campaign.get("protocol") == 6:
        folder = (campaign.get("report_figures") or {}).get("directory")
        folders = [Path(root) / folder] if folder else []
    else:
        folders = sorted((Path(root) / "figures").glob("revision-*"), key=lambda p: int(p.name.split("-")[1]))
    if folders:
        print("\nFigures:")
        for name in ("capture.png", "boosting.png"):
            if (folders[-1] / name).is_file():
                print(f"  {folders[-1] / name}")
    if campaign.get("protocol") == 6:
        from agenticdd.llm.host import MODEL_BOUNDARIES, TERMINAL

        # A request can open the report turn, generate plots and charge the campaign.
        status = session.get("status")
        if status in TERMINAL:
            return _next(root, "report")
        pause = campaign.get("pause") or {}
        if pause.get("kind") == "waiver":
            print("The operator can sign this waiver with waive or decline it with steer.")
            print(json.dumps(pause.get("payload"), indent=1))
            return _next(root, "stop")
        question = session.get("clarification") if status == "awaiting_clarification" else pause.get("question")
        if question:
            print(question)
            return _next(root, "answer")
        if status == "awaiting_provider":
            return _next(root, "wait")
        if status in MODEL_BOUNDARIES:
            return _next(root, "next")
        print(session.get("error") or f"Session status is {status}.")
        return _next(root, "stop")
    over = session.get("status") == "completed" or "no model turn available" in str(_cli("request", root).get("error", ""))
    _next(root, "report" if over else "next")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[1] not in ("next", "reply", "wait", "again", "answer", "summary") or (argv[1] in ("reply", "answer") and len(argv) < 3):
        print(__doc__)
        return 2
    root, command = argv[0], argv[1]
    if not Path(root).is_dir():
        print(f"{root} is not a campaign folder")
        return 2
    if command == "next":
        show(root)
    elif command == "again":
        show(root, again=True)
    elif command == "reply":
        reply(root, argv[2])
    elif command == "wait":
        wait(root)
    elif command == "summary":
        summary(root)
    else:
        answer(root, " ".join(argv[2:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
