"""Mine, prune, diversify, and report congestion association rules."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

LOGGER = logging.getLogger(__name__)
CONGESTION_ORDER = ["Low", "Medium", "High", "Severe"]
CONGESTION_COLOURS = {
    "Low": "#2ca02c",
    "Medium": "#1f77b4",
    "High": "#ff7f0e",
    "Severe": "#d62728",
}


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_paths() -> tuple[Path, ...]:
    part3 = repository_root() / "part3_machine_learning"
    return (
        part3 / "data" / "model_data.csv",
        part3 / "metrics",
        part3 / "figures",
        part3 / "reports" / "association_rule_interpretations.md",
        part3 / "logs" / "association_rules.log",
    )


def parse_arguments() -> argparse.Namespace:
    data, metrics, figures, report, log = default_paths()
    parser = argparse.ArgumentParser(
        description="Mine diverse, non-redundant congestion association rules."
    )
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--metrics-dir", type=Path, default=metrics)
    parser.add_argument("--figures-dir", type=Path, default=figures)
    parser.add_argument("--report-output", type=Path, default=report)
    parser.add_argument("--log-file", type=Path, default=log)
    parser.add_argument("--min-support", type=float, default=0.03)
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--max-len", type=int, default=4)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--per-consequent", type=int, default=3)
    parser.add_argument("--lift-tolerance", type=float, default=0.02)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def safe_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return path.name


def configure_logging(path: Path, debug: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    LOGGER.setLevel(level)
    LOGGER.handlers.clear()
    LOGGER.propagate = False
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(path, mode="w", encoding="utf-8"),
    ):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


def time_band(hour: int) -> str:
    if hour < 6:
        return "Overnight"
    if hour < 10:
        return "MorningPeak"
    if hour < 16:
        return "Midday"
    if hour < 19:
        return "EveningPeak"
    return "Evening"


def build_transactions(data: pd.DataFrame) -> list[list[str]]:
    required = {
        "hour", "is_weekend", "is_holiday", "is_low_visibility",
        "is_severe_weather", "has_precipitation", "congestion_category",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Model data is missing columns: {missing}")

    transactions: list[list[str]] = []
    for row in data.itertuples():
        transactions.append([
            f"Time={time_band(int(row.hour))}",
            f"DayType={'Weekend' if row.is_weekend else 'Weekday'}",
            f"Holiday={'Yes' if row.is_holiday else 'No'}",
            f"Visibility={'Low' if row.is_low_visibility else 'Normal'}",
            f"SevereWeather={'Yes' if row.is_severe_weather else 'No'}",
            f"Precipitation={'Yes' if row.has_precipitation else 'No'}",
            f"Congestion={row.congestion_category}",
        ])
    return transactions


def itemset_text(value: frozenset[str]) -> str:
    return " + ".join(sorted(value))


def consequent_category(value: frozenset[str]) -> str:
    return next(iter(value)).split("=", 1)[1]


def filter_congestion_rules(rules: pd.DataFrame) -> pd.DataFrame:
    valid_consequent = rules["consequents"].map(
        lambda items: len(items) == 1
        and next(iter(items)).startswith("Congestion=")
    )
    no_congestion_input = ~rules["antecedents"].map(
        lambda items: any(item.startswith("Congestion=") for item in items)
    )
    filtered = rules.loc[valid_consequent & no_congestion_input].copy()
    filtered["congestion_category"] = filtered["consequents"].map(
        consequent_category
    )
    filtered["antecedent_length"] = filtered["antecedents"].map(len)
    filtered["antecedents_text"] = filtered["antecedents"].map(itemset_text)
    filtered["consequents_text"] = filtered["consequents"].map(itemset_text)
    return filtered.sort_values(
        ["lift", "confidence", "support", "antecedent_length"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def prune_redundant_rules(
    rules: pd.DataFrame, lift_tolerance: float
) -> pd.DataFrame:
    if lift_tolerance < 0:
        raise ValueError("--lift-tolerance must be non-negative.")

    ordered = rules.sort_values(
        ["congestion_category", "antecedent_length", "lift", "confidence", "support"],
        ascending=[True, True, False, False, False],
    )
    kept: list[int] = []
    for index, candidate in ordered.iterrows():
        redundant = False
        for kept_index in kept:
            simpler = ordered.loc[kept_index]
            same_consequent = (
                simpler["congestion_category"] == candidate["congestion_category"]
            )
            proper_subset = (
                simpler["antecedents"].issubset(candidate["antecedents"])
                and len(simpler["antecedents"]) < len(candidate["antecedents"])
            )
            small_lift_gain = (
                candidate["lift"] - simpler["lift"] < lift_tolerance
            )
            if same_consequent and proper_subset and small_lift_gain:
                redundant = True
                break
        if not redundant:
            kept.append(index)

    return ordered.loc[kept].sort_values(
        ["lift", "confidence", "support"], ascending=False
    ).reset_index(drop=True)


def select_diverse_rules(
    rules: pd.DataFrame, per_consequent: int
) -> pd.DataFrame:
    if per_consequent <= 0:
        raise ValueError("--per-consequent must be greater than zero.")

    selected = []
    for category in CONGESTION_ORDER:
        subset = rules.loc[
            rules["congestion_category"].eq(category)
        ].head(per_consequent)
        if subset.empty:
            LOGGER.warning("No retained rules found for Congestion=%s.", category)
        else:
            selected.append(subset)
    if not selected:
        raise ValueError("No diverse congestion rules could be selected.")

    diverse = pd.concat(selected, ignore_index=True)
    diverse["category_order"] = pd.Categorical(
        diverse["congestion_category"],
        categories=CONGESTION_ORDER,
        ordered=True,
    )
    return diverse.sort_values(
        ["category_order", "lift", "confidence", "support"],
        ascending=[True, False, False, False],
    ).drop(columns="category_order").reset_index(drop=True)


def plain_language(row: object) -> str:
    antecedent = row.antecedents_text.replace("=", " ").replace(" + ", ", ")
    category = row.congestion_category.lower()
    return (
        f"When {antecedent}, {category} congestion appeared in "
        f"{row.confidence:.1%} of matching observations. The combination occurred "
        f"in {row.support:.1%} of all observations and was associated with "
        f"{category} congestion {row.lift:.2f} times as often as expected from the "
        f"overall frequency of that congestion category."
    )


def output_columns() -> list[str]:
    return [
        "antecedents_text", "consequents_text", "antecedent support",
        "consequent support", "support", "confidence", "lift", "leverage",
        "conviction",
    ]


def save_rule_tables(
    frequent: pd.DataFrame,
    all_rules: pd.DataFrame,
    congestion_rules: pd.DataFrame,
    pruned_rules: pd.DataFrame,
    diverse_rules: pd.DataFrame,
    metrics_dir: Path,
    top_count: int,
) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)

    frequent_output = frequent.copy()
    frequent_output["itemsets"] = frequent_output["itemsets"].map(itemset_text)
    frequent_output.to_csv(metrics_dir / "frequent_itemsets.csv", index=False)

    all_output = all_rules.copy()
    all_output["antecedents_text"] = all_output["antecedents"].map(itemset_text)
    all_output["consequents_text"] = all_output["consequents"].map(itemset_text)

    columns = output_columns()
    all_output[columns].to_csv(
        metrics_dir / "association_rules.csv", index=False
    )
    congestion_rules.head(top_count)[columns].to_csv(
        metrics_dir / "top_congestion_rules.csv", index=False
    )
    extra = ["congestion_category", "antecedent_length"]
    pruned_rules[columns + extra].to_csv(
        metrics_dir / "pruned_congestion_rules.csv", index=False
    )
    diverse_rules[columns + extra].to_csv(
        metrics_dir / "top_diverse_congestion_rules.csv", index=False
    )


def save_diverse_plot(rules: pd.DataFrame, output: Path) -> None:
    """Render a self-contained chart whose legend cannot be cropped."""
    from matplotlib.patches import Rectangle

    plot_data = rules.copy()
    plot_data["label"] = (
        plot_data["antecedents_text"] + " → " + plot_data["consequents_text"]
    )
    rank = {category: index for index, category in enumerate(CONGESTION_ORDER)}
    plot_data["category_rank"] = plot_data["congestion_category"].map(rank)
    plot_data = plot_data.sort_values(
        ["category_rank", "lift"], ascending=[False, True]
    )

    height = max(8.0, 0.62 * len(plot_data) + 3.2)
    fig, axis = plt.subplots(figsize=(16, height))
    fig.subplots_adjust(left=0.47, right=0.94, bottom=0.11, top=0.82)

    colours = plot_data["congestion_category"].map(CONGESTION_COLOURS)
    bars = axis.barh(
        plot_data["label"], plot_data["lift"], color=colours, height=0.78
    )
    axis.axvline(1, linestyle="--", color="gray", linewidth=1.5)
    axis.set_title("Diverse Congestion Association Rules by Lift", pad=12)
    axis.set_xlabel("Lift")
    axis.set_ylabel("Rule")
    axis.grid(axis="x", alpha=0.2)

    maximum_lift = float(plot_data["lift"].max())
    axis.set_xlim(0, maximum_lift * 1.14)
    for bar, value in zip(bars, plot_data["lift"]):
        axis.text(
            bar.get_width() + maximum_lift * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            ha="left",
            fontsize=9,
        )

    # Dedicated legend band inside the figure canvas. This does not depend on
    # tight_layout, bbox_extra_artists, or an outside-axis bounding box.
    legend_axis = fig.add_axes([0.47, 0.865, 0.47, 0.075])
    legend_axis.set_xlim(0, 1)
    legend_axis.set_ylim(0, 1)
    legend_axis.axis("off")
    legend_axis.text(0.0, 0.78, "Consequent", weight="bold", va="center")
    present = [
        category for category in CONGESTION_ORDER
        if category in set(plot_data["congestion_category"])
    ]
    positions = [0.02, 0.26, 0.52, 0.76]
    for x, category in zip(positions, present):
        legend_axis.add_patch(
            Rectangle(
                (x, 0.18), 0.045, 0.28,
                facecolor=CONGESTION_COLOURS[category],
                edgecolor="none",
            )
        )
        legend_axis.text(
            x + 0.055, 0.32, f"Congestion={category}", va="center", fontsize=9
        )
    legend_axis.plot([0.02, 0.065], [0.04, 0.04], "--", color="gray", lw=1.5)
    legend_axis.text(0.075, 0.04, "Dashed line: independence (lift = 1)", va="center", fontsize=9)

    fig.text(
        0.705,
        0.035,
        "Rules are descriptive associations in historical records and do not establish causation.",
        ha="center",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white", pad_inches=0.15)
    plt.close(fig)

def save_report(
    diverse: pd.DataFrame,
    output: Path,
    min_support: float,
    min_confidence: float,
    lift_tolerance: float,
    full_count: int,
    pruned_count: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Association-Rule Interpretations",
        "",
        f"Thresholds: support >= {min_support:.1%}, confidence >= {min_confidence:.1%}.",
        f"Redundancy rule: a longer antecedent was suppressed when a simpler subset "
        f"with the same consequent was within {lift_tolerance:.2f} lift.",
        "",
        f"The workflow found {full_count} congestion-focused rules before pruning and "
        f"retained {pruned_count} non-redundant rules.",
        "",
        "Lift above 1 indicates that the consequent occurs more often with the "
        "antecedent than expected from its overall frequency.",
        "",
    ]
    for category in CONGESTION_ORDER:
        subset = diverse.loc[diverse["congestion_category"].eq(category)]
        if subset.empty:
            continue
        lines.extend([f"## Congestion={category}", ""])
        for number, row in enumerate(subset.itertuples(), 1):
            lines.append(
                f"{number}. **{row.antecedents_text} -> {row.consequents_text}** "
                f"(support {row.support:.1%}, confidence {row.confidence:.1%}, "
                f"lift {row.lift:.2f})."
            )
            lines.append(f"   {plain_language(row)}")
        lines.append("")
    lines.extend([
        "## Limitation",
        "",
        "These rules describe associations in historical records and do not establish "
        "causation. Rules with larger antecedents can apply to narrower subgroups even "
        "when confidence and lift are high.",
    ])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        from mlxtend.preprocessing import TransactionEncoder
    except ImportError as exc:
        raise ImportError(
            "mlxtend is required. Install it with: python -m pip install mlxtend"
        ) from exc

    if not 0 < args.min_support <= 1:
        raise ValueError("--min-support must be in (0, 1].")
    if not 0 < args.min_confidence <= 1:
        raise ValueError("--min-confidence must be in (0, 1].")
    if args.top <= 0:
        raise ValueError("--top must be greater than zero.")

    data = pd.read_csv(args.data)
    transactions = build_transactions(data)
    encoder = TransactionEncoder()
    encoded = pd.DataFrame(
        encoder.fit(transactions).transform(transactions),
        columns=encoder.columns_,
    )
    LOGGER.info(
        "Encoded %d transactions across %d items from %s.",
        len(encoded), encoded.shape[1], safe_path(args.data),
    )
    LOGGER.debug("Transaction items: %s", list(encoded.columns))

    frequent = apriori(
        encoded,
        min_support=args.min_support,
        use_colnames=True,
        max_len=args.max_len,
    )
    if frequent.empty:
        raise ValueError("No frequent itemsets found; lower --min-support.")

    all_rules = association_rules(
        frequent,
        metric="confidence",
        min_threshold=args.min_confidence,
    )
    if all_rules.empty:
        raise ValueError("No association rules found; lower the thresholds.")

    congestion_rules = filter_congestion_rules(all_rules)
    if congestion_rules.empty:
        raise ValueError("No congestion-consequent rules met the thresholds.")

    pruned_rules = prune_redundant_rules(
        congestion_rules, args.lift_tolerance
    )
    diverse_rules = select_diverse_rules(
        pruned_rules, args.per_consequent
    )

    save_rule_tables(
        frequent,
        all_rules,
        congestion_rules,
        pruned_rules,
        diverse_rules,
        args.metrics_dir,
        args.top,
    )
    save_diverse_plot(
        diverse_rules, args.figures_dir / "association_rules_lift.png"
    )
    save_report(
        diverse_rules,
        args.report_output,
        args.min_support,
        args.min_confidence,
        args.lift_tolerance,
        len(congestion_rules),
        len(pruned_rules),
    )

    category_counts = (
        diverse_rules["congestion_category"].value_counts().to_dict()
    )
    LOGGER.info(
        "Found %d congestion-focused rules; retained %d after redundancy pruning.",
        len(congestion_rules), len(pruned_rules),
    )
    LOGGER.info(
        "Saved %d diverse rules across congestion categories: %s.",
        len(diverse_rules), category_counts,
    )


def main() -> int:
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting congestion association-rule mining.")
    try:
        run(args)
    except (OSError, ValueError, ImportError, pd.errors.ParserError):
        LOGGER.error("Association-rule workflow failed.", exc_info=True)
        return 1
    LOGGER.info("Association-rule workflow completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
