"""Operator-only commands for settled campaign databases."""

import argparse
import json
from pathlib import Path
import sqlite3

from agenticdd.core import archive_stream, campaign_archive


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agenticdd archive", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    pack = sub.add_parser("pack", help="create a private archive and keep the original")
    pack.add_argument("campaign", type=Path)
    pack.add_argument("--out", type=Path, required=True, help="a new directory")
    pack.add_argument("--codec", choices=sorted(archive_stream.EXTENSIONS), default="lzma")
    for action, help_text in (("verify", "check an archive against its campaign"),
                              ("restore", "restore only into the original empty database path")):
        command = sub.add_parser(action, help=help_text)
        command.add_argument("directory", type=Path)
        command.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "pack":
            receipt = campaign_archive.pack(args.campaign, args.out, args.codec)
        elif args.action == "verify":
            receipt = campaign_archive.verify(args.campaign, args.directory)
        else:
            receipt = campaign_archive.restore(args.campaign, args.directory)
    except FileExistsError as exc:
        parser.error(f"destination already exists, refusing to overwrite {exc}")
    except BlockingIOError:
        parser.error("campaign is locked")
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(receipt, sort_keys=True))
    return 0
