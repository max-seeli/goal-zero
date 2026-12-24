import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from matplotlib import font_manager

from scripts.analysis.plot_gas_graph_ablation import VARIANTS, create_table
from scripts.analysis.utils.plotting import icml_rc, save_figure


@pytest.mark.parametrize("column", ("half", "full"))
def test_relative_width_scales_dimensions_without_scaling_fonts(column):
    base = icml_rc(column=column, nrows=2, ncols=3)
    relative = icml_rc(column=column, rel_width=0.8, nrows=2, ncols=3)
    assert relative["figure.figsize"] == pytest.approx([x * 0.8 for x in base["figure.figsize"]])
    for key in ("font.size", "axes.labelsize", "axes.titlesize", "figure.titlesize", "legend.fontsize", "xtick.labelsize", "ytick.labelsize"):
        assert relative[key] == base[key]


def test_column_and_subplot_grid_sizes_preserve_shared_fonts():
    base = icml_rc()
    full = icml_rc(column="full", nrows=2, ncols=3)
    assert base["figure.figsize"][0] == 3.25
    assert full["figure.figsize"][0] == 6.75
    assert full["figure.figsize"][1] == pytest.approx(base["figure.figsize"][1] * 6.75 / 3.25 * 2 / 3)
    for key in ("font.size", "axes.labelsize", "axes.titlesize", "figure.titlesize", "legend.fontsize", "xtick.labelsize", "ytick.labelsize"):
        assert full[key] == base[key]


def test_style_renders_text_and_math_without_external_fonts_or_latex(tmp_path):
    original = plt.rcParams.copy()
    with plt.rc_context(icml_rc()):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label="Method")
        ax.set(xlabel=r"Steps $t$", ylabel="Normalized return", title="Ablation")
        ax.legend()
        font_path = font_manager.findfont(ax.xaxis.label.get_fontproperties(), fallback_to_default=False)
        assert font_manager.FontProperties(fname=font_path).get_name() == "STIXGeneral"
        assert not plt.rcParams["text.usetex"]
        for path in save_figure(fig, tmp_path / "plot"):
            assert path.stat().st_size > 0
        assert not plt.fignum_exists(fig.number)
    assert plt.rcParams == original


def test_latex_uses_the_tueplots_times_configuration():
    rc = icml_rc(usetex=True)
    assert rc["text.usetex"]
    assert r"\usepackage{times}" in rc["text.latex.preamble"]


@pytest.mark.parametrize("include_temporal_dense", (False, True))
def test_ablation_table_preserves_normalized_returns(include_temporal_dense):
    report = {
        "variants": {
            name: {"seed_means": {0: mean - 50, 1: mean, 2: mean + 50}}
            for (name, _), mean in zip(VARIANTS, (-300, -400, -500, -700))
        }
    }
    if not include_temporal_dense:
        del report["variants"]["temporal_dense"]
    table = create_table(report)
    # For three seeds, t(0.975, 2) * 5 / sqrt(3) rounds to 12.4.
    assert r"TE + clusters & Local & {\boldmath$70.0 \pm 12.4$}" in table
    assert r"Uniform & Local & $60.0 \pm 12.4$" in table
    assert r"Uniform & All edges & $30.0 \pm 12.4$" in table
    assert (r"TE + clusters & All edges & $50.0 \pm 12.4$" in table) == include_temporal_dense


def test_ablation_table_single_seed_has_no_confidence_interval():
    report = {"variants": {name: {"seed_means": {0: -300}} for name, _ in VARIANTS}}
    table = create_table(report)
    assert r"TE + clusters & Local & {\boldmath$70.0$}" in table
    assert r"\pm" not in table
