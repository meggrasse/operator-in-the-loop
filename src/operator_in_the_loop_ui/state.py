"""Shared runtime state for the Dash UI."""

from __future__ import annotations

from operator_in_the_loop import DataModel

DATA_MODEL = DataModel.load_properties()
