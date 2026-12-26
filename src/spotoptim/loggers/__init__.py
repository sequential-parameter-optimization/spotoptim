# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pluggable optimization loggers for SpotOptim."""

from .console import ConsoleLogger
from .html_report import (
    HTMLReportLogger,
    has_auto_refresh,
    load_html_report_data,
    render_html_report,
)
from .jsonl import JSONLLogger, jsonl_to_dataframe, load_jsonl
from .notebook import NotebookPlotLogger
from .protocol import BaseLogger, OptimizationLogger
from .tensorboard import TensorBoardLogger
from .trackio import TrackioLogger

__all__ = [
    "OptimizationLogger",
    "BaseLogger",
    "ConsoleLogger",
    "NotebookPlotLogger",
    "JSONLLogger",
    "HTMLReportLogger",
    "TrackioLogger",
    "TensorBoardLogger",
    "render_html_report",
    "load_html_report_data",
    "has_auto_refresh",
    "load_jsonl",
    "jsonl_to_dataframe",
]
