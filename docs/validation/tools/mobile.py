"""Standalone narrow figures. Reflow the panels, annotations, data and labels."""
from editorial import arguments
from boxes import panels
from systems import gallery, load_systems
from charts import charts


if __name__ == "__main__":
    args = arguments(__doc__, fixtures=True, charts=True)
    charts(args, True)
    sets = load_systems()
    gallery(args, True, sets)
    panels(args, True, sets)
