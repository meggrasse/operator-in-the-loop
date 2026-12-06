from __future__ import annotations

from dash import Dash

from . import callbacks
from .layout import build_layout

app = Dash(
    __name__,
    title="Operator in the Loop Dashboard",
    update_title=None,
)
server = app.server
app.layout = build_layout()
