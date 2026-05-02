from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
matplotlib.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


PALETTE = {
    "static": "#2E4057",
    "flexible": "#048A81",
    "actual": "#E76F51",
    "favorable": "#06A77D",
    "unfavorable": "#D62246",
    "neutral": "#A8AABC",
    "background": "#F7F9FC",
}




@dataclass
class CostDriver:

    name: str
    fixed_cost: float          
    variable_cost_per_unit: float  
    category: str = "Operating"    

    def total_cost(self, units: float) -> float:
        return self.fixed_cost + self.variable_cost_per_unit * units


@dataclass
class RevenueDriver:

    name: str
    selling_price_per_unit: float   # EUR per unit
    budget_units: float             # planned sales volume

    def total_revenue(self, units: float) -> float:
        return self.selling_price_per_unit * units


@dataclass
class StaticBudget:

    company_name: str
    period: str
    budget_units: float
    revenue_drivers: List[RevenueDriver]
    cost_drivers: List[CostDriver]

    @property
    def total_revenue(self) -> float:
        return sum(r.total_revenue(self.budget_units) for r in self.revenue_drivers)

    @property
    def total_costs(self) -> float:
        return sum(c.total_cost(self.budget_units) for c in self.cost_drivers)

    @property
    def operating_income(self) -> float:
        return self.total_revenue - self.total_costs

    def cost_breakdown(self) -> pd.DataFrame:
        rows = [
            {
                "Line Item": c.name,
                "Category": c.category,
                "Fixed": c.fixed_cost,
                "Variable": c.variable_cost_per_unit * self.budget_units,
                "Total": c.total_cost(self.budget_units),
            }
            for c in self.cost_drivers
        ]
        return pd.DataFrame(rows)

    def to_summary(self) -> pd.Series:
        return pd.Series(
            {
                "Budget Units": self.budget_units,
                "Total Revenue": self.total_revenue,
                "Total Costs": self.total_costs,
                "Operating Income": self.operating_income,
            }
        )



@dataclass
class FlexibleBudget:

    static_budget: StaticBudget
    actual_units: float

    @property
    def total_revenue(self) -> float:
        return sum(
            r.total_revenue(self.actual_units)
            for r in self.static_budget.revenue_drivers
        )

    @property
    def total_costs(self) -> float:
        return sum(
            c.total_cost(self.actual_units) for c in self.static_budget.cost_drivers
        )

    @property
    def operating_income(self) -> float:
        return self.total_revenue - self.total_costs

    def to_summary(self) -> pd.Series:
        return pd.Series(
            {
                "Actual Units": self.actual_units,
                "Total Revenue": self.total_revenue,
                "Total Costs": self.total_costs,
                "Operating Income": self.operating_income,
            }
        )




@dataclass
class ActualResults:

    units_produced_sold: float
    revenue_items: Dict[str, float]    
    cost_items: Dict[str, float]       
    @property
    def total_revenue(self) -> float:
        return sum(self.revenue_items.values())

    @property
    def total_costs(self) -> float:
        return sum(self.cost_items.values())

    @property
    def operating_income(self) -> float:
        return self.total_revenue - self.total_costs

    def to_summary(self) -> pd.Series:
        return pd.Series(
            {
                "Actual Units": self.units_produced_sold,
                "Total Revenue": self.total_revenue,
                "Total Costs": self.total_costs,
                "Operating Income": self.operating_income,
            }
        )



class VarianceAnalyser:


    def __init__(
        self,
        static: StaticBudget,
        flexible: FlexibleBudget,
        actual: ActualResults,
    ) -> None:
        self.static = static
        self.flexible = flexible
        self.actual = actual

    @staticmethod
    def _label(variance: float, is_revenue: bool = True) -> str:
        if abs(variance) < 0.01:
            return "–"
        if is_revenue:
            return "F" if variance > 0 else "U"
        return "F" if variance < 0 else "U"


    @property
    def sales_volume_variance_revenue(self) -> float:
        return self.flexible.total_revenue - self.static.total_revenue

    @property
    def sales_volume_variance_cost(self) -> float:
        return self.flexible.total_costs - self.static.total_costs

    @property
    def flexible_budget_variance_revenue(self) -> float:
        return self.actual.total_revenue - self.flexible.total_revenue

    @property
    def flexible_budget_variance_cost(self) -> float:
        return self.actual.total_costs - self.flexible.total_costs

    @property
    def total_static_variance_revenue(self) -> float:
        return self.actual.total_revenue - self.static.total_revenue

    @property
    def total_static_variance_cost(self) -> float:
        return self.actual.total_costs - self.static.total_costs

    def variance_report(self) -> pd.DataFrame:
        rows = [
            {
                "Metric": "Revenue",
                "Static Budget (€)": self.static.total_revenue,
                "Flexible Budget (€)": self.flexible.total_revenue,
                "Actual (€)": self.actual.total_revenue,
                "Sales Vol. Var. (€)": self.sales_volume_variance_revenue,
                "Sales Vol. Var. F/U": self._label(
                    self.sales_volume_variance_revenue, is_revenue=True
                ),
                "Flexible Var. (€)": self.flexible_budget_variance_revenue,
                "Flexible Var. F/U": self._label(
                    self.flexible_budget_variance_revenue, is_revenue=True
                ),
                "Total Static Var. (€)": self.total_static_variance_revenue,
                "Total Static Var. F/U": self._label(
                    self.total_static_variance_revenue, is_revenue=True
                ),
            },
            {
                "Metric": "Total Costs",
                "Static Budget (€)": self.static.total_costs,
                "Flexible Budget (€)": self.flexible.total_costs,
                "Actual (€)": self.actual.total_costs,
                "Sales Vol. Var. (€)": self.sales_volume_variance_cost,
                "Sales Vol. Var. F/U": self._label(
                    self.sales_volume_variance_cost, is_revenue=False
                ),
                "Flexible Var. (€)": self.flexible_budget_variance_cost,
                "Flexible Var. F/U": self._label(
                    self.flexible_budget_variance_cost, is_revenue=False
                ),
                "Total Static Var. (€)": self.total_static_variance_cost,
                "Total Static Var. F/U": self._label(
                    self.total_static_variance_cost, is_revenue=False
                ),
            },
            {
                "Metric": "Operating Income",
                "Static Budget (€)": self.static.operating_income,
                "Flexible Budget (€)": self.flexible.operating_income,
                "Actual (€)": self.actual.operating_income,
                "Sales Vol. Var. (€)": (
                    self.flexible.operating_income - self.static.operating_income
                ),
                "Sales Vol. Var. F/U": self._label(
                    self.flexible.operating_income - self.static.operating_income
                ),
                "Flexible Var. (€)": (
                    self.actual.operating_income - self.flexible.operating_income
                ),
                "Flexible Var. F/U": self._label(
                    self.actual.operating_income - self.flexible.operating_income
                ),
                "Total Static Var. (€)": (
                    self.actual.operating_income - self.static.operating_income
                ),
                "Total Static Var. F/U": self._label(
                    self.actual.operating_income - self.static.operating_income
                ),
            },
        ]
        df = pd.DataFrame(rows).set_index("Metric")
        return df

    def line_item_variance(self) -> pd.DataFrame:
        rows = []
        for cd in self.static.cost_drivers:
            static_val = cd.total_cost(self.static.budget_units)
            flex_val = cd.total_cost(self.actual.units_produced_sold)
            actual_val = self.actual.cost_items.get(cd.name, 0.0)
            rows.append(
                {
                    "Cost Line": cd.name,
                    "Category": cd.category,
                    "Static (€)": static_val,
                    "Flexible (€)": flex_val,
                    "Actual (€)": actual_val,
                    "Flex Variance (€)": actual_val - flex_val,
                    "F/U": self._label(actual_val - flex_val, is_revenue=False),
                }
            )
        return pd.DataFrame(rows).set_index("Cost Line")



class BudgetVisualiser:

    def __init__(self, analyser: VarianceAnalyser) -> None:
        self.va = analyser


    @staticmethod
    def _fmt_eur(x: float, _pos=None) -> str:
        return f"€{x/1_000:.0f}K"

    def _base_fig(self, title: str, figsize=(12, 6)):
        fig, ax = plt.subplots(figsize=figsize, facecolor=PALETTE["background"])
        ax.set_facecolor(PALETTE["background"])
        ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
        return fig, ax


    def plot_budget_vs_actual(self, save_path: Optional[str] = None) -> plt.Figure:
        categories = ["Revenue", "Total Costs", "Operating Income"]
        static_vals = [
            self.va.static.total_revenue,
            self.va.static.total_costs,
            self.va.static.operating_income,
        ]
        flex_vals = [
            self.va.flexible.total_revenue,
            self.va.flexible.total_costs,
            self.va.flexible.operating_income,
        ]
        actual_vals = [
            self.va.actual.total_revenue,
            self.va.actual.total_costs,
            self.va.actual.operating_income,
        ]

        x = np.arange(len(categories))
        w = 0.25
        fig, ax = self._base_fig(
            "VeranoTex S.p.A. – Static Budget vs Flexible Budget vs Actual Results"
        )

        b1 = ax.bar(x - w, static_vals, w, label="Static Budget", color=PALETTE["static"])
        b2 = ax.bar(x, flex_vals, w, label="Flexible Budget", color=PALETTE["flexible"])
        b3 = ax.bar(x + w, actual_vals, w, label="Actual Results", color=PALETTE["actual"])

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 3_000,
                    f"€{h/1_000:.0f}K",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(self._fmt_eur))
        ax.legend(framealpha=0.3)
        ax.set_ylabel("EUR")
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, bbox_inches="tight")
        return fig


    def plot_variance_bridge(self, save_path: Optional[str] = None) -> plt.Figure:
        """Operating Income waterfall: Static → Volume Var → Flex Var → Actual."""
        vol_var = self.va.flexible.operating_income - self.va.static.operating_income
        flex_var = self.va.actual.operating_income - self.va.flexible.operating_income

        labels = ["Static Budget OI", "Sales Volume\nVariance", "Flexible\nVariance", "Actual OI"]
        values = [self.va.static.operating_income, vol_var, flex_var, self.va.actual.operating_income]
        bottoms = [0, self.va.static.operating_income,
                   self.va.static.operating_income + vol_var, 0]
        colors = [
            PALETTE["static"],
            PALETTE["favorable"] if vol_var >= 0 else PALETTE["unfavorable"],
            PALETTE["favorable"] if flex_var >= 0 else PALETTE["unfavorable"],
            PALETTE["actual"],
        ]

        fig, ax = self._base_fig("Operating Income Variance Bridge (Waterfall Chart)", figsize=(11, 6))
        bars = ax.bar(labels, values, bottom=bottoms, color=colors, width=0.5, edgecolor="white", linewidth=0.8)

        for i in range(len(labels) - 2):
            top = bottoms[i] + values[i]
            ax.plot([i + 0.25, i + 0.75], [top, top], "k--", linewidth=0.6, alpha=0.4)

        for bar, val in zip(bars, values):
            ypos = bar.get_y() + bar.get_height() / 2
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    f"€{val/1_000:+.1f}K", ha="center", va="center",
                    color="white", fontweight="bold", fontsize=9)

        ax.yaxis.set_major_formatter(mticker.FuncFormatter(self._fmt_eur))
        ax.set_ylabel("EUR")
        legend_patches = [
            mpatches.Patch(color=PALETTE["favorable"], label="Favourable"),
            mpatches.Patch(color=PALETTE["unfavorable"], label="Unfavourable"),
        ]
        ax.legend(handles=legend_patches, framealpha=0.3)
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, bbox_inches="tight")
        return fig


    def plot_cost_variance_heatmap(self, save_path: Optional[str] = None) -> plt.Figure:
        df = self.va.line_item_variance()
        variances = df["Flex Variance (€)"].values
        items = df.index.tolist()

        fig, ax = self._base_fig("Cost Line-Item Flexible Variance Analysis", figsize=(10, 6))
        colors = [PALETTE["favorable"] if v <= 0 else PALETTE["unfavorable"] for v in variances]
        bars = ax.barh(items, variances, color=colors, height=0.55, edgecolor="white")

        ax.axvline(0, color="black", linewidth=0.8)
        for bar, val in zip(bars, variances):
            xpos = val + (2_000 if val >= 0 else -2_000)
            ha = "left" if val >= 0 else "right"
            ax.text(xpos, bar.get_y() + bar.get_height() / 2,
                    f"€{val/1_000:+.1f}K  ({'U' if val > 0 else 'F'})",
                    va="center", ha=ha, fontsize=9)

        ax.xaxis.set_major_formatter(mticker.FuncFormatter(self._fmt_eur))
        ax.set_xlabel("Variance (Actual − Flexible Budget)")
        legend_patches = [
            mpatches.Patch(color=PALETTE["favorable"], label="Favourable (Actual < Flexible)"),
            mpatches.Patch(color=PALETTE["unfavorable"], label="Unfavourable (Actual > Flexible)"),
        ]
        ax.legend(handles=legend_patches, loc="lower right", framealpha=0.3)
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, bbox_inches="tight")
        return fig

    def plot_cost_composition(self, save_path: Optional[str] = None) -> plt.Figure:
        df = self.va.static.cost_breakdown()
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=PALETTE["background"])
        fig.suptitle("Cost Structure: Fixed vs Variable Components", fontsize=13, fontweight="bold")

        for ax in axes:
            ax.set_facecolor(PALETTE["background"])

        ax1 = axes[0]
        x = np.arange(len(df))
        ax1.bar(x, df["Fixed"], label="Fixed", color=PALETTE["static"])
        ax1.bar(x, df["Variable"], bottom=df["Fixed"], label="Variable", color=PALETTE["flexible"])
        ax1.set_xticks(x)
        ax1.set_xticklabels(df["Line Item"], rotation=35, ha="right", fontsize=8)
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(self._fmt_eur))
        ax1.set_title("Stacked Fixed / Variable per Cost Line")
        ax1.legend()

        ax2 = axes[1]
        totals = df.groupby("Category")["Total"].sum()
        wedges, texts, autotexts = ax2.pie(
            totals.values,
            labels=totals.index,
            autopct="%1.1f%%",
            startangle=120,
            colors=[PALETTE["static"], PALETTE["flexible"], PALETTE["actual"], PALETTE["neutral"]],
        )
        for at in autotexts:
            at.set_fontsize(9)
        ax2.set_title("Total Cost by Category")

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, bbox_inches="tight")
        return fig

    def save_all(self, prefix: str = "charts") -> List[str]:
        paths = [
            f"{prefix}_1_budget_vs_actual.png",
            f"{prefix}_2_variance_bridge.png",
            f"{prefix}_3_cost_variance.png",
            f"{prefix}_4_cost_composition.png",
        ]
        self.plot_budget_vs_actual(save_path=paths[0])
        self.plot_variance_bridge(save_path=paths[1])
        self.plot_cost_variance_heatmap(save_path=paths[2])
        self.plot_cost_composition(save_path=paths[3])
        return paths


def build_mock_scenario():
    revenue_drivers = [
        RevenueDriver("Fabric Panel Sales", selling_price_per_unit=45.0, budget_units=10_000),
    ]

    cost_drivers = [
        CostDriver("Raw Materials (Wool)",     fixed_cost=0,        variable_cost_per_unit=12.50, category="Manufacturing"),
        CostDriver("Direct Labour",            fixed_cost=0,        variable_cost_per_unit=8.00,  category="Manufacturing"),
        CostDriver("Machine Overheads",        fixed_cost=55_000,   variable_cost_per_unit=2.00,  category="Manufacturing"),
        CostDriver("Quality Control",          fixed_cost=18_000,   variable_cost_per_unit=0.50,  category="Manufacturing"),
        CostDriver("Logistics & Warehousing",  fixed_cost=22_000,   variable_cost_per_unit=1.20,  category="Operating"),
        CostDriver("Sales & Marketing (SG&A)", fixed_cost=30_000,   variable_cost_per_unit=0.80,  category="SG&A"),
        CostDriver("General & Administration", fixed_cost=25_000,   variable_cost_per_unit=0.00,  category="SG&A"),
    ]

    static = StaticBudget(
        company_name="VeranoTex S.p.A.",
        period="Q1 2024",
        budget_units=10_000,
        revenue_drivers=revenue_drivers,
        cost_drivers=cost_drivers,
    )

    actual_units = 11_500
    actual = ActualResults(
        units_produced_sold=actual_units,
        revenue_items={
            "Fabric Panel Sales": 43.0 * actual_units,   
        },
        cost_items={
            "Raw Materials (Wool)":     149_800,  
            "Direct Labour":            96_200,    
            "Machine Overheads":        77_500,    
            "Quality Control":          24_100,   
            "Logistics & Warehousing":  39_200,  
            "Sales & Marketing (SG&A)": 34_900,   
            "General & Administration": 26_500,    
        },
    )

    flexible = FlexibleBudget(static_budget=static, actual_units=actual_units)
    return static, flexible, actual



def _print_section(title: str, df: pd.DataFrame) -> None:
    bar = "═" * 90
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)
    pd.set_option("display.float_format", lambda x: f"€{x:,.0f}" if abs(x) > 1 else f"{x}")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 120)
    print(df.to_string())
    print()


def run_full_report(static, flexible, actual) -> VarianceAnalyser:
    print("\n" + "█" * 90)
    print(f"  COMPUTATIONAL ACCOUNTING REPORT — {static.company_name}  |  Period: {static.period}")
    print("█" * 90)

    analyser = VarianceAnalyser(static, flexible, actual)

    summary = pd.DataFrame(
        {
            "Static Budget": static.to_summary(),
            "Flexible Budget": flexible.to_summary(),
            "Actual Results": actual.to_summary(),
        }
    )
    _print_section("SECTION 1 – THREE-COLUMN BUDGET SUMMARY", summary)

    vr = analyser.variance_report()
    _print_section("SECTION 2 – VARIANCE ANALYSIS REPORT", vr)

    li = analyser.line_item_variance()
    _print_section("SECTION 3 – LINE-ITEM COST VARIANCE (Flexible Budget)", li)

  
    print("═" * 90)
    print("  SECTION 4 – KEY PERFORMANCE INDICATORS")
    print("═" * 90)
    margin_static = static.operating_income / static.total_revenue * 100
    margin_actual = actual.operating_income / actual.total_revenue * 100
    vol_var = flexible.operating_income - static.operating_income
    flex_var = actual.operating_income - flexible.operating_income
    total_var = actual.operating_income - static.operating_income
    print(f"  Planned Operating Margin         : {margin_static:.1f}%")
    print(f"  Actual Operating Margin          : {margin_actual:.1f}%")
    print(f"  Volume Variance (Operating Inc.) : €{vol_var:+,.0f}  ({'F' if vol_var >= 0 else 'U'})")
    print(f"  Flexible Variance (Operating Inc): €{flex_var:+,.0f}  ({'F' if flex_var >= 0 else 'U'})")
    print(f"  Total Static Variance (OI)       : €{total_var:+,.0f}  ({'F' if total_var >= 0 else 'U'})")
    print("═" * 90 + "\n")

    return analyser


if __name__ == "__main__":
    static, flexible, actual = build_mock_scenario()
    analyser = run_full_report(static, flexible, actual)

    print("Generating visualisations …")
    vis = BudgetVisualiser(analyser)
    saved_paths = vis.save_all()
    for p in saved_paths:
        print(f"  ✓  Saved → {p}")
    print("\nAll tasks complete.\n")
