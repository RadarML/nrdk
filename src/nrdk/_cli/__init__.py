"""Various CLI utilities for NRDK."""

import operator
from functools import reduce
from typing import Annotated, Any

import tyro

from .export import cli_export
from .inspect import cli_inspect
from .upgrade import cli_upgrade
from .validate import cli_validate


def make_annotation(name, func):
    return Annotated[
        Any,
        tyro.conf.subcommand(
            name, description=func.__doc__.split('\n\n')[0],
            constructor=func
        )
    ]


def cli_main() -> None:
    commands = {
        "inspect": cli_inspect,
        "export": cli_export,
        "upgrade-config": cli_upgrade,
        "validate": cli_validate,
    }

    return tyro.cli(reduce(operator.or_, (
        make_annotation(k, commands[k]) for k in sorted(commands.keys()))))
