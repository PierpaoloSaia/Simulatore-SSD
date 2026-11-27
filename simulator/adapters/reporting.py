"""Scrittura degli artefatti prodotti dalla simulazione."""
import json
from pathlib import Path

import pandas as pd

from simulator.adapters.visualization import save_profit_comparison


def save_outputs(*, root: Path, results_dir: Path, df, profits: dict,
                 strategies: dict, profiles, avg_by_hour: dict, source: str,
                 args, miners) -> Path:
    """Scrive grafico, report JSON e tabella CSV della simulazione."""
    results_dir.mkdir(exist_ok=True)
    chart_path = save_profit_comparison(
        avg_by_hour, results_dir / "strategies-comparison.png"
    )

    report = {
        "metadata": {
            "n_hours": len(df),
            "start_utc": str(df.timestamp.min()),
            "end_utc_exclusive": args.end,
            "source": source,
            "algorithm": "Stochastic Subgradient Descent (original optimizer ported)",
            "note": "Net ancillary-service objective (-cost in paper), not total mining-farm revenue. Service prices and deployment distribution are illustrative assumptions.",
            "seed": args.seed,
            "iterations": args.iterations,
            "reg_up_price_usd_mw_h": args.reg_up_price,
            "price_responsive_price_usd_mw_h": args.reg_down_price,
            "reg_up_probability_assumption": args.reg_up_probability,
            "deployment_mean_assumption": args.deployment_mean,
            "fleet_capacity_mw": sum(miner.capacity_mw for miner in miners),
            "miner_types": [
                {"name": miner.name, "capacity_mw": miner.capacity_mw,
                 "energy_intensity_mwh_per_btc": miner.energy_intensity}
                for miner in miners
            ],
        },
        "average_profit_usd_h": {key: float(profit.mean()) for key, profit in profits.items()},
        "total_net_value_usd": {key: float(profit.sum()) for key, profit in profits.items()},
        "hourly_profit_usd": {key: values.tolist() for key, values in profits.items()},
        "hourly_profiles_mw": {key: values.tolist() for key, values in strategies.items()},
        "average_by_hour": avg_by_hour,
    }
    (results_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    table = {"timestamp": df.timestamp}
    table.update({key: values for key, values in profits.items()})
    table["ssd_reg_up_mw"] = profiles[:, 0]
    table["ssd_price_responsive_mw"] = profiles[:, 1]
    pd.DataFrame(table).to_csv(results_dir / "hourly_profits.csv", index=False)
    return chart_path
