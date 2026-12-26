# Written with the help of Claude (Anthropic), used as a coding assistant to write: common figure style, saving of figures.
"""Common style for the figures of the paper.

Every notebook that draws a figure calls `set_style()` once and saves each figure
with `save_figure()`, so all figures share the same font (Computer Modern, like
the text of the paper), the same font sizes, the same colours and the same width.
Figures are saved as vector PDF (used by the paper) and as PNG (for quick viewing).
"""
import matplotlib as mpl

# Width of the text block of the paper, in inches. Figures are drawn
# at this width so that they are included at 100 % and fonts keep their size.
TEXT_WIDTH = 6.0

# Colours used in every figure.
ASSET_COLORS = {"wti": "#1b6ca8", "brent": "#5b8c2a", "gold": "#c9932b"}
STRATEGY_STYLES = {
    # name: (colour, line style)
    "buy_and_hold": ("#8c8c8c", "-"),
    "trend_rule": ("#000000", "-"),
    "logit_base": ("#1b6ca8", "-"),
    "logit_gpr": ("#1b6ca8", "--"),
    "ada_base": ("#d9711c", "-"),
    "ada_gpr": ("#d9711c", "--"),
}
RISK_COLOR = "#b2182b"   # geopolitical risk and high-risk weeks
NEUTRAL_COLOR = "#8c8c8c"


def set_style():
    """Apply the common figure style."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,   # minus signs in Computer Modern
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 0.9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,                     # embed fonts as TrueType
    })


def figsize(height_ratio=0.45, width=TEXT_WIDTH):
    """Figure size in inches: full text width, height as a share of the width."""
    return (width, width * height_ratio)


def save_figure(fig, path):
    """Save a figure as vector PDF and as PNG. `path` is given without extension."""
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)


# Readable names for the variables, used on axis labels (the Computer Modern font
# has no underscore, and code names are harder to read in a figure).
READABLE = {
    "signal": "trend position", "mom_1": "1-week return", "mom_4": "4-week return",
    "mom_12": "12-week return", "mom_26": "26-week return", "vol_12": "volatility",
    "trend_strength": "trend strength", "log_vix": "log VIX", "d_vix": "change in VIX",
    "ret_eurusd": "EUR/USD return", "d_yield_10y": "change in 10y yield",
    "log_gpr_ai": "log AI-GPR", "gpr_ai_shock": "AI-GPR shock",
    "log_gpr_oil": "log oil GPR", "gpr_oil_shock": "oil GPR shock",
    "gpr_oil_nregions": "regions with oil risk", "gpr_threats_share": "share of threats",
    "signal_x_gpr_ai_shock": "position x AI-GPR shock",
    "signal_x_gpr_oil_shock": "position x oil GPR shock",
}


def readable(name):
    """Readable label for a variable name."""
    return READABLE.get(name, name.replace("_", " "))


def plain_log_ticks(ax):
    """Plain numbers (0.5, 1, 2, ...) instead of powers of ten on a log y axis."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
