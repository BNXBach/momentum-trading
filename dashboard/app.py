from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt



def pretty_name(strategy: str) -> str:
    if strategy in STRATEGY_DESCRIPTIONS:
        return STRATEGY_DESCRIPTIONS[strategy]["name"]

    names = {
        "conventional_winners_only": "Conventional winners-only",
        "tsmom_long_only": "TSMOM long-only",
        "trend_salience_winners_only": "Trend-salience winners-only",
    }
    return names.get(strategy, strategy.replace("_", " ").title())

def cost_impact_chart(cost_impact: pd.DataFrame) -> None:
    chart_data = cost_impact.copy()
    chart_data = chart_data.reset_index()
    chart_data = chart_data.rename(columns={"strategy": "strategy_id"})

    chart_data["Strategy"] = chart_data["strategy_id"].apply(pretty_name)
    chart_data["CAGR impact"] = chart_data["cagr_drop"] * 100.0

    chart = (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X(
                "CAGR impact:Q",
                title="CAGR impact from spread costs, percentage points",
            ),
            y=alt.Y(
                "Strategy:N",
                title="Strategy",
                sort="-x",
            ),
            tooltip=[
                alt.Tooltip("Strategy:N"),
                alt.Tooltip("CAGR impact:Q", format=".2f"),
                alt.Tooltip("fixed_cagr:Q", title="Fixed-cost CAGR", format=".2%"),
                alt.Tooltip("spread_cagr:Q", title="Spread-cost CAGR", format=".2%"),
            ],
        )
        .properties(
            title="Transaction-cost sensitivity",
            height=330,
        )
        .interactive()
    )

    st.altair_chart(chart, use_container_width=True)



def methodology_strip(strategies: list[str]) -> None:
    cols = st.columns(len(strategies))

    for col, strategy in zip(cols, strategies):
        info = STRATEGY_DESCRIPTIONS.get(
            strategy,
            {
                "name": pretty_name(strategy),
                "role": "Strategy",
                "method": "No description available.",
            },
        )

        with col:
            research_card(
                label=info["role"],
                value=info["name"],
                detail=info["method"],
                accent=strategy == "volatility_adjusted_rank_weighted_momentum",
            )

def format_table(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.copy()
    renamed.index = [pretty_name(idx) for idx in renamed.index]
    renamed = renamed.rename(
        columns={
            "cagr": "CAGR",
            "ann_vol": "Ann. vol",
            "sharpe": "Sharpe",
            "sortino": "Sortino",
            "var_95": "VaR 95%",
            "es_95": "ES 95%",
            "max_drawdown": "Max drawdown",
        }
    )
    return renamed


def add_project_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1450px;
        }

        .project-hero {
            padding: 1.6rem 1.8rem;
            border-radius: 22px;
            background:
                radial-gradient(circle at top left, rgba(245,158,11,0.20), transparent 32%),
                linear-gradient(135deg, #111827 0%, #0B1020 60%, #111827 100%);
            border: 1px solid rgba(245,158,11,0.22);
            margin-bottom: 1.3rem;
        }

        .project-hero h1 {
            margin-bottom: 0.35rem;
            font-size: 2.35rem;
            letter-spacing: -0.04em;
        }

        .project-hero p {
            color: #CBD5E1;
            font-size: 1.02rem;
            margin-bottom: 0;
            max-width: 980px;
        }

        .research-card {
            padding: 1.05rem 1.15rem;
            border-radius: 18px;
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.18);
            min-height: 132px;
        }

        .research-card-accent {
            border: 1px solid rgba(245,158,11,0.35);
            background:
                linear-gradient(135deg, rgba(245,158,11,0.13), rgba(15,23,42,0.85));
        }

        .research-label {
            color: #94A3B8;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.25rem;
        }

        .research-value {
            color: #F8FAFC;
            font-size: 1.28rem;
            font-weight: 750;
            line-height: 1.25;
            margin-bottom: 0.35rem;
        }

        .research-detail {
            color: #CBD5E1;
            font-size: 0.93rem;
            line-height: 1.35;
        }

        .section-brief {
            padding: 0.95rem 1.1rem;
            border-radius: 16px;
            background: rgba(15, 23, 42, 0.72);
            border-left: 4px solid #F59E0B;
            color: #D7DCE5;
            margin-bottom: 1rem;
        }

        .section-brief strong {
            color: #FBBF24;
        }

        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            padding: 1rem;
            border-radius: 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def research_card(
    label: str,
    value: str,
    detail: str,
    accent: bool = False,
) -> None:
    card_class = "research-card research-card-accent" if accent else "research-card"

    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="research-label">{label}</div>
            <div class="research-value">{value}</div>
            <div class="research-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def prepare_chart_data(df: pd.DataFrame, strategies: list[str]) -> pd.DataFrame:
    chart_data = df[strategies].copy()
    chart_data = chart_data.reset_index()
    chart_data = chart_data.rename(columns={chart_data.columns[0]: "date"})

    chart_data = chart_data.melt(
        id_vars="date",
        var_name="strategy",
        value_name="value",
    )

    return chart_data


def line_chart(
    df: pd.DataFrame,
    strategies: list[str],
    title: str,
    y_title: str,
    log_scale: bool = False,
):
    chart_data = prepare_chart_data(df, strategies)

    y_scale = alt.Scale(type="log") if log_scale else alt.Scale()

    chart = (
        alt.Chart(chart_data)
        .mark_line()
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("value:Q", title=y_title, scale=y_scale),
            color=alt.Color("strategy:N", title="Strategy"),
            tooltip=[
                alt.Tooltip("date:T", title="Date"),
                alt.Tooltip("strategy:N", title="Strategy"),
                alt.Tooltip("value:Q", title=y_title, format=",.4f"),
            ],
        )
        .properties(
            title=title,
            height=420,
        )
        .interactive()
    )

    st.altair_chart(chart, use_container_width=True)




TABLE_DIR = Path("reports/tables")

SCENARIOS = {
    "Fixed 10 bps": "fixed_10bps",
    "Fixed + spread": "fixed_plus_spread",
}

LONG_SHORT_STRATEGIES = [
    "conventional_momentum",
    "time_series_momentum",
    "volatility_adjusted_momentum",
    "volatility_adjusted_rank_weighted_momentum",
]

BENCHMARK_STRATEGIES = [
    "equal_weighted",
    "conventional_winners_only",
    "tsmom_long_only",
    "trend_salience_winners_only",
]

CORE_STRATEGIES = LONG_SHORT_STRATEGIES + ["equal_weighted"]


STRATEGY_DESCRIPTIONS = {
    "conventional_momentum": {
        "name": "Conventional momentum",
        "role": "Baseline long-short strategy",
        "method": "Ranks stocks by past 12-month cumulative return.",
    },
    "time_series_momentum": {
        "name": "Time-series momentum",
        "role": "Most robust long-short engine",
        "method": "Uses each stock's own past return sign to determine long or short exposure.",
    },
    "volatility_adjusted_momentum": {
        "name": "Vol-adjusted momentum",
        "role": "Risk-adjusted signal",
        "method": "Ranks stocks by past return divided by past volatility.",
    },
    "volatility_adjusted_rank_weighted_momentum": {
        "name": "Vol-adjusted rank-weighted",
        "role": "Best full-sample long-short candidate",
        "method": "Combines risk-adjusted momentum with stronger weights for stronger signals.",
    },
    "equal_weighted": {
        "name": "Equal-weighted benchmark",
        "role": "Long-only market benchmark",
        "method": "Holds all eligible stocks equally, without a momentum signal.",
    },
}




def load_csv(name: str, index_col=0) -> pd.DataFrame:
    path = TABLE_DIR / name
    return pd.read_csv(path, index_col=index_col, parse_dates=True)


def compute_drawdown(wealth: pd.DataFrame) -> pd.DataFrame:
    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1.0
    return drawdown


def main() -> None:
    st.set_page_config(
        page_title="Momentum Strategy Research Dashboard",
        layout="wide",
    )

    add_project_css()

    scenario_label = st.sidebar.selectbox(
        "Transaction cost scenario",
        list(SCENARIOS.keys()),
    )
    scenario = SCENARIOS[scenario_label]

    net_summary = load_csv(f"{scenario}_net_summary.csv")
    core_net_summary = load_csv(f"{scenario}_core_net_summary.csv")
    net_wealth = load_csv(f"{scenario}_net_wealth.csv")

    cost_impact = load_csv("transaction_cost_impact_core_strategies.csv")
    subperiod = load_csv(
        f"{scenario}_core_subperiod_summary.csv",
        index_col=[0, 1],
    )

    st.markdown(
        f"""
        <div class="project-hero">
            <h1>Momentum Strategy Research Dashboard</h1>
            <p>
                Monthly U.S. common stocks, price ≥ $5, 1926–2022.
                Comparing long-short momentum engines, long-only benchmarks,
                and transaction-cost sensitivity.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"Active transaction cost scenario: **{scenario_label}**")

    best_long_short = "volatility_adjusted_rank_weighted_momentum"
    robust_strategy = "time_series_momentum"
    benchmark = "equal_weighted"

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        research_card(
            label="Best long-short candidate",
            value=pretty_name(best_long_short),
            detail=(
                f"CAGR {net_summary.loc[best_long_short, 'cagr']:.2%} · "
                f"Sharpe {net_summary.loc[best_long_short, 'sharpe']:.2f}"
            ),
            accent=True,
        )

    with col2:
        research_card(
            label="Most stable engine",
            value=pretty_name(robust_strategy),
            detail=(
                f"Max drawdown {net_summary.loc[robust_strategy, 'max_drawdown']:.2%} · "
                f"Vol {net_summary.loc[robust_strategy, 'ann_vol']:.2%}"
            ),
        )

    with col3:
        research_card(
            label="Implementation risk",
            value="Spread costs matter",
            detail=(
                f"{cost_impact.loc[best_long_short, 'cagr_drop']:.2%} CAGR impact "
                "under the spread-cost stress test."
            ),
        )

    with col4:
        research_card(
            label="Long-only benchmark",
            value=pretty_name(benchmark),
            detail=(
                f"CAGR {net_summary.loc[benchmark, 'cagr']:.2%} · "
                f"Max drawdown {net_summary.loc[benchmark, 'max_drawdown']:.2%}"
            ),
        )
    st.markdown("### Research verdict")

    verdict_col1, verdict_col2, verdict_col3 = st.columns([1.2, 1.2, 1])

    with verdict_col1:
        st.markdown(
            """
            <div class="section-brief">
            <strong>Best research strategy:</strong><br>
            Vol-adjusted rank-weighted momentum has the strongest full-sample
            long-short result under fixed transaction costs.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with verdict_col2:
        st.markdown(
            """
            <div class="section-brief">
            <strong>Most robust long-short engine:</strong><br>
            Time-series momentum has the cleanest drawdown profile and performs
            more consistently across historical subperiods.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with verdict_col3:
        st.markdown(
            """
            <div class="section-brief">
            <strong>Main limitation:</strong><br>
            Spread-based transaction costs materially weaken the long-short
            implementations.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Long-short engine",
            "2. Cost stress test",
            "3. Regime robustness",
            "4. Long-only comparison",
            "5. Appendix metrics",
        ]
    )

    with tab1:
        st.subheader("Long-short momentum engine")

        st.markdown(
            """
            <div class="section-brief">
            <strong>Research lens:</strong> Long-short momentum compares past winners
            against past losers while limiting net market exposure.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Strategy methodology")

        methodology_strip(
            [
                "conventional_momentum",
                "time_series_momentum",
                "volatility_adjusted_momentum",
                "volatility_adjusted_rank_weighted_momentum",
            ]
        )

        st.write("")


        selected = st.multiselect(
            "Long-short strategies",
            LONG_SHORT_STRATEGIES,
            default=LONG_SHORT_STRATEGIES,
            format_func=pretty_name,
        )

        if selected:
            line_chart(
                net_wealth,
                selected,
                title="Long-short net wealth growth",
                y_title="Portfolio value of $1 initial investment",
                log_scale=False,
            )

            drawdown = compute_drawdown(net_wealth[selected])
            line_chart(
                drawdown,
                selected,
                title="Long-short drawdowns",
                y_title="Drawdown from previous peak",
                log_scale=False,
            )

            st.dataframe(
                format_table(net_summary.loc[selected]).style.format("{:.4f}"),
                use_container_width=True,
            )

    with tab2:
        st.subheader("Transaction-cost stress test")

        st.markdown(
            """
            <div class="section-brief">
            <strong>Implementation lens:</strong> Fixed costs are the baseline; spread costs
            stress-test liquidity and execution risk.
            </div>
            """,
            unsafe_allow_html=True,
        )

        display_cost = cost_impact.copy()
        display_cost.index = [pretty_name(idx) for idx in display_cost.index]

        display_cost = display_cost.rename(
            columns={
                "fixed_cagr": "Fixed-cost CAGR",
                "spread_cagr": "Spread-cost CAGR",
                "cagr_drop": "CAGR impact",
                "fixed_sharpe": "Fixed-cost Sharpe",
                "spread_sharpe": "Spread-cost Sharpe",
                "sharpe_drop": "Sharpe impact",
                "fixed_max_drawdown": "Fixed-cost max DD",
                "spread_max_drawdown": "Spread-cost max DD",
            }
        )
        st.markdown("#### Cost impact visual")

        cost_impact_chart(cost_impact)

        st.dataframe(
            display_cost.style.format("{:.4f}"),
            use_container_width=True,
        )

        st.write(
            "Key message: long-short strategies are much more sensitive to "
            "spread-based trading costs than the equal-weighted benchmark."
        )

    with tab3:
        st.subheader("Regime robustness")

        st.markdown(
            """
            <div class="section-brief">
            <strong>Robustness lens:</strong> A credible strategy should survive across
            different market regimes, not only in the full sample.
            </div>
            """,
            unsafe_allow_html=True,
        )

        subperiod_display = subperiod.copy()
        subperiod_display.index = pd.MultiIndex.from_tuples(
            [
                (period, pretty_name(strategy))
                for period, strategy in subperiod_display.index
            ],
            names=["Period", "Strategy"],
        )

        subperiod_display = subperiod_display.rename(
            columns={
                "cagr": "CAGR",
                "ann_vol": "Ann. vol",
                "sharpe": "Sharpe",
                "max_drawdown": "Max drawdown",
            }
        )

        st.dataframe(
            subperiod_display.style.format("{:.4f}"),
            use_container_width=True,
        )

        st.write(
            "Key message: time-series momentum is the most stable across regimes, "
            "while the volatility-adjusted rank-weighted strategy is strongest "
            "in the full fixed-cost sample but weaker after 2000."
        )

    with tab4:
        st.subheader("Long-only comparison")

        st.markdown(
            """
            <div class="section-brief">
            <strong>Practical lens:</strong> Long-only portfolios are easier to implement
            and capture the equity premium, but they are not market-neutral.
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_benchmarks = st.multiselect(
            "Long-only / benchmark strategies",
            BENCHMARK_STRATEGIES,
            default=["equal_weighted", "conventional_winners_only"],
            format_func=pretty_name,
        )

        if selected_benchmarks:
            use_log_scale = st.checkbox(
                "Use log scale for long-only wealth chart",
                value=True,
            )

            line_chart(
                net_wealth,
                selected_benchmarks,
                title="Long-only net wealth growth",
                y_title="Portfolio value of $1 initial investment",
                log_scale=use_log_scale,
            )

            benchmark_drawdown = compute_drawdown(net_wealth[selected_benchmarks])
            line_chart(
                benchmark_drawdown,
                selected_benchmarks,
                title="Long-only drawdowns",
                y_title="Drawdown from previous peak",
                log_scale=False,
            )

    with tab5:
        st.subheader("Appendix metrics")

        st.write(
            "Full net performance table for all implemented strategies under "
            f"the selected cost scenario: {scenario_label}."
        )

        st.dataframe(
            format_table(net_summary).style.format("{:.4f}"),
            use_container_width=True,
        )

    st.divider()

    st.subheader("Presentation conclusion")

    st.markdown(
        """
        <div class="section-brief">
        <strong>Final interpretation:</strong>
        Under fixed transaction costs, enhanced long-short momentum is attractive,
        especially the volatility-adjusted rank-weighted strategy. However, the
        spread-cost stress test shows that implementation costs are a major obstacle.
        Long-only benchmarks remain more practical from an absolute-return
        perspective, but they carry much larger market exposure and deeper drawdowns.
        </div>
        """,
        unsafe_allow_html=True,
    )
if __name__ == "__main__":
    main()