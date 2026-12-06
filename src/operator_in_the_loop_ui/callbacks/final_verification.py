"""Final Verification section callbacks."""

from __future__ import annotations

from dash import callback, Input, Output, State
from dash.exceptions import PreventUpdate

from operator_in_the_loop import ProfileKind

from ..state import DATA_MODEL
from ..status_messages import FINAL_VERIFICATION_STATUS_MESSAGE


@callback(
    Output("profile-store", "data"),
    Input("confirm-profile", "n_clicks"),  # allows callback to fire when Select button is clicked
    State("profile-decision", "value"),
    prevent_initial_call=True,
)
def select_profile(n_clicks: int, profile_decision: str):
    return profile_decision


@callback(
    Output("verification-section-status", "children"),
    Output("verification-section-status", "className"),
    Output("verification-section-body", "hidden"),
    Input("profile-store", "data"),
)
def update_verification_section_visibility(confirmed_profile):
    if not confirmed_profile:
        return (
            FINAL_VERIFICATION_STATUS_MESSAGE,
            "status-ok card-status",
            True,
        )
    profile_kind = ProfileKind(confirmed_profile)
    return (
        profile_kind.value.upper(),
        "status-ok card-status profile-badge",
        False,
    )


@callback(
    Output("time-based-flow-modulation", "figure"),
    Output("flow-modulation", "figure"),
    Input("profile-store", "data"),
)
def update_verification_plots(confirmed_profile):
    if not confirmed_profile:
        raise PreventUpdate
    profile_kind = ProfileKind(confirmed_profile)
    return (
        DATA_MODEL.time_based_flow_modulation_plot(profile_kind=profile_kind),
        DATA_MODEL.flow_modulation_plot(profile_kind=profile_kind),
    )
