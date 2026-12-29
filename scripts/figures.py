"""Rebuild paper figures, GitHub figures and LaTeX table fragments."""

from . import plots, tables

if __name__ == "__main__":
    plots.draw_all()
    tables.render()
