"""Utilitas MLflow Model Registry: alias champion / challenger (K3).

    python -m src.models.registry show
    python -m src.models.registry promote --version 3     # jadikan versi 3 @champion
"""
from __future__ import annotations

import argparse
import os

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from ..data.config import load_params

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous-champion"


def setup(params: dict | None = None) -> tuple[MlflowClient, str]:
    p = params or load_params()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", p["train"]["tracking_uri"]))
    return MlflowClient(), p["train"]["model_name"]


def get_alias(client: MlflowClient, name: str, alias: str):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def promote(client: MlflowClient, name: str, version: str | int) -> None:
    """Jadikan `version` champion; champion lama disimpan sebagai previous-champion."""
    old = get_alias(client, name, CHAMPION)
    if old is not None and str(old.version) != str(version):
        client.set_registered_model_alias(name, PREVIOUS, old.version)
    client.set_registered_model_alias(name, CHAMPION, str(version))
    ch = get_alias(client, name, CHALLENGER)
    if ch is not None and str(ch.version) == str(version):
        client.delete_registered_model_alias(name, CHALLENGER)
    print(f"[registry] {name} v{version} sekarang @{CHAMPION}")


def show(client: MlflowClient, name: str) -> None:
    for alias in (CHAMPION, CHALLENGER, PREVIOUS):
        mv = get_alias(client, name, alias)
        print(f"@{alias:<18} " + (f"v{mv.version}  run={mv.run_id}  threshold={mv.tags.get('threshold')}"
                                   if mv else "-"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    pr = sub.add_parser("promote")
    pr.add_argument("--version", required=True)
    args = ap.parse_args(argv)
    client, name = setup()
    if args.cmd == "promote":
        promote(client, name, args.version)
    show(client, name)


if __name__ == "__main__":
    main()
