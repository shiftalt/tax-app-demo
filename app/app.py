from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shiny import App, reactive, render, req, ui

# In shinylive, files sitting next to app.py are bundled and readable like this.
DATA_PATH = Path(__file__).parent / "prov_tax_bracket.csv"
OPEN_ENDED = {"", "inf", "unlimited"}


# --------------------------------------------------------------------------
# Data loading / calculation
# --------------------------------------------------------------------------
def _num(s: pd.Series) -> pd.Series:
    """Strip $, %, commas and whitespace, then convert to float."""
    return pd.to_numeric(s.str.replace(r"[$%,\s]", "", regex=True), errors="coerce")


def load_brackets(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    raw = raw.apply(lambda c: c.str.strip())

    upper = _num(raw["upper_bracket"])
    upper = upper.where(~raw["upper_bracket"].str.lower().isin(OPEN_ENDED), np.inf)

    df = pd.DataFrame(
        {
            "tax_year": pd.to_numeric(raw["tax_year"]).astype(int),
            "province": raw["province"],
            "order": pd.to_numeric(raw["bracket_order"]).astype(int),
            "lower": _num(raw["lower_bracket"]),
            "upper": upper,
            "rate": _num(raw["bracket_rate"]) / 100.0,
        }
    )
    return df.sort_values(["tax_year", "province", "order"]).reset_index(drop=True)


def tax_by_province(brackets: pd.DataFrame, year: int, income: float) -> pd.DataFrame:
    """Vectorised version of total_tax(): income falling in each bracket x rate."""
    sub = brackets[brackets["tax_year"] == year]
    in_bracket = (np.minimum(income, sub["upper"]) - sub["lower"]).clip(lower=0)
    out = (
        (in_bracket * sub["rate"])
        .groupby(sub["province"])
        .sum()
        .rename("tax_owed")
        .reset_index()
    )
    out["avg_rate"] = out["tax_owed"] / income * 100
    return out


BRACKETS = load_brackets(DATA_PATH)  # small file: load once per session
YEARS = sorted(BRACKETS["tax_year"].unique().tolist(), reverse=True)

METRICS = {
    "tax_owed": ("Total tax owed ($)", lambda v: f"${v:,.0f}"),
    "avg_rate": ("Average (effective) tax rate (%)", lambda v: f"{v:.2f}%"),
}

# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.input_numeric("income", "Annual taxable income ($)", 120_000, min=0, step=5_000),
        ui.input_select(
            "year", "Tax year", {str(y): str(y) for y in YEARS}, selected=str(YEARS[0])
        ),
        ui.input_radio_buttons(
            "metric",
            "Chart metric",
            {k: v[0] for k, v in METRICS.items()},
            selected="avg_rate",
        ),
        width=300,
    ),
    ui.layout_columns(
        ui.card(ui.card_header("Provincial comparison"), ui.output_plot("chart", height="420px")),
        ui.card(ui.card_header("Details"), ui.output_data_frame("table")),
        col_widths=(12, 12),
    ),
    title="Provincial Income Tax Comparison",
)


# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------
def server(input, output, session):
    @reactive.calc
    def results() -> pd.DataFrame:
        income = input.income()
        req(income is not None, income > 0)
        return tax_by_province(BRACKETS, int(input.year()), float(income))

    @render.plot
    def chart():
        df = results().sort_values(input.metric(), ascending=False)
        label, fmt = METRICS[input.metric()]

        fig, ax = plt.subplots()
        bars = ax.bar(df["province"], df[input.metric()], color="#2f6fb3")
        ax.bar_label(bars, labels=[fmt(v) for v in df[input.metric()]], padding=3, fontsize=9)
        ax.set_ylabel(label)
        ax.set_title(f"{input.year()} tax on ${input.income():,.0f}")
        ax.margins(y=0.12)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig

    @render.data_frame
    def table():
        df = results().sort_values("tax_owed", ascending=False)
        shown = pd.DataFrame(
            {
                "Province": df["province"],
                "Tax owed": df["tax_owed"].map(METRICS["tax_owed"][1]),
                "Average rate": df["avg_rate"].map(METRICS["avg_rate"][1]),
            }
        )
        return render.DataGrid(shown, width="100%")


app = App(app_ui, server)
