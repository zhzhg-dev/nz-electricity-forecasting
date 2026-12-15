"""Shared drawing conventions for the electricity workspace."""

import plotly.graph_objects as go
import streamlit as st

INK = "#1C292E"
TEAL = "#007568"
MUTED = "#56686D"
SLATE = "#6D8290"
OCHRE = "#996137"
BAND = "rgba(22, 147, 127, 0.13)"
GRID = "#E8EDED"
FONT = '"Helvetica Neue", "Segoe UI", Helvetica, Arial, sans-serif'


def polish(fig: go.Figure) -> go.Figure:
    """No ambient Plotly themes: axes, focus labels and legends use the page scale."""
    fig.update_layout(
        template="none", paper_bgcolor="white", plot_bgcolor="white", dragmode=False,
        colorway=[TEAL, SLATE, OCHRE, INK], font=dict(family=FONT, size=12, color=MUTED),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family=FONT, color="white", size=13)),
        legend=dict(font=dict(color=INK, size=12), bgcolor="rgba(0,0,0,0)", tracegroupgap=4),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True, fixedrange=True, title_standoff=12,
                     title_font_size=12, tickfont_size=11, ticks="outside", ticklen=6, tickcolor="white")
    fig.update_yaxes(zerolinecolor="#BDC9CA", gridcolor=GRID, showgrid=True, automargin=True, title_standoff=12,
                     fixedrange=True, title_font_size=12, tickfont_size=11, ticks="outside",
                     ticklen=6, tickcolor="white")
    return fig


def plot(fig, *, area=st):
    area.plotly_chart(polish(fig), use_container_width=True, theme=None,
                      config={"displayModeBar": False, "scrollZoom": False, "responsive": True})
