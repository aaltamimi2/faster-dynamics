"""Generate the validation charts and mechanism diagrams."""
from editorial import arguments
import control_figure
import drift_figure
import engine
import rate_figure
import screen_figure
import paired
import mechanisms
import profile_panels


def charts(args, narrow):
    # Verify all requested external evidence before emitting any new charts.
    rates = rate_figure.inputs(args.rates_stock)
    stress = screen_figure.inputs(args.screen_stock)
    engine.draw(args, narrow)
    rate_figure.draw(args, narrow, rates)
    drift_figure.draw(args, narrow)
    control_figure.draw(args, narrow)
    screen_figure.draw(args, narrow, stress)
    paired.rates(args, narrow)
    paired.tests(args, narrow)
    profile_panels.stepcost(args, narrow)
    profile_panels.charged(args, narrow)
    mechanisms.layout(args, narrow)
    mechanisms.sparse(args, narrow)


if __name__ == "__main__":
    charts(arguments(__doc__, charts=True), False)
