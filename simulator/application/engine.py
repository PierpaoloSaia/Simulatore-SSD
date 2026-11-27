"""Motore SSD derivato dal progetto originale: algoritmo stocastico del paper."""
import random
import numpy as np
from simulator.domain.mining_model import MinerType
from simulator.domain.service_model import AncillaryService
from simulator.domain.deployment import generate_epsilon_scenario
from simulator.algorithms.ssd import stochastic_subgradient_descent
from simulator.application.evaluation import evaluate_profile

TOTAL_CAPACITY_MW = 250.0
DEFAULT_MINERS = [MinerType('Efficient', 100.0, 110.0),
                  MinerType('Less efficient', 150.0, 130.0)]


def scenarios_for_rows(df, seed=17, reg_up_price=35.0, reg_down_price=30.0,
                       reg_up_probability=0.5, deployment_mean=0.5):
    random.seed(seed)
    return [generate_epsilon_scenario(
        float(row.btc_usd), float(row.electricity_usd_mwh),
        reg_up_probability=reg_up_probability, deployment_mean=deployment_mean,
        reg_up_price=reg_up_price, reg_down_price=reg_down_price)
        for row in df.itertuples(index=False)]


def optimize_profile(miners, scenarios, iterations=500, seed=17):
    """Ottimizza con SSD; i prezzi di mercato variano per scenario.

    L'ottimizzatore originale usa campionamento casuale degli scenari e la
    proiezione sul simplesso di capacità ammissibile. Il seed rende il run
    riproducibile.
    """
    random.seed(seed)
    services = [AncillaryService('Reg-up', scenarios[0].service_prices[0]),
                AncillaryService('Price-responsive', scenarios[0].service_prices[1])]
    initial = [TOTAL_CAPACITY_MW / 2, TOTAL_CAPACITY_MW / 2]
    btc = float(np.mean([s.bitcoin_price for s in scenarios]))
    elec = float(np.mean([s.electricity_price for s in scenarios]))
    profile, history, gradients, steps = stochastic_subgradient_descent(
        miners=miners, services=services, initial_c=initial,
        bitcoin_price=btc, electricity_price=elec,
        num_iterations=iterations, num_samples=max(1, min(100, len(scenarios))),
        scenarios=scenarios)
    return np.asarray(profile, dtype=float), history, gradients, steps


def optimize_hourly_profiles(df, iterations=500, seed=17, **scenario_kwargs):
    miners = DEFAULT_MINERS
    scenarios = scenarios_for_rows(df, seed=seed, **scenario_kwargs)
    # Profile specific to hour-of-day, trained only on observations for that hour.
    profiles = np.zeros((len(df), 2), dtype=float)
    hours = df['timestamp'].dt.hour.to_numpy()
    for hour in range(24):
        idx = np.where(hours == hour)[0]
        if not len(idx):
            continue
        hour_scenarios = [scenarios[i] for i in idx]
        profile, *_ = optimize_profile(miners, hour_scenarios, iterations, seed + hour)
        profiles[idx, :] = profile
    # Fixed profile: single SSD optimization across all observations.
    fixed, *_ = optimize_profile(miners, scenarios, iterations, seed + 1000)
    return profiles, fixed, scenarios
