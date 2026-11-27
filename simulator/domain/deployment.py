"""Scenari di deployment per servizi Reg-up/Reg-down.

Il paper richiede una distribuzione congiunta dei deployment; nel caso
Reg-up/Reg-down i due servizi sono mutuamente esclusivi. In assenza di serie
storiche di attivazione, le probabilità qui sotto sono ipotesi esplicite
configurabili, non dati osservati.
"""
from dataclasses import dataclass
import random

@dataclass
class DeploymentScenario:
    bitcoin_price: float
    electricity_price: float
    epsilon: list[float]
    service_prices: list[float]


def generate_epsilon_scenario(bitcoin_price: float, electricity_price: float,
                              reg_up_probability: float = 0.5,
                              deployment_mean: float = 0.5,
                              reg_up_price: float = 35.0,
                              reg_down_price: float = 30.0) -> DeploymentScenario:
    if not 0 <= reg_up_probability <= 1:
        raise ValueError('reg_up_probability deve essere compresa tra 0 e 1')
    if not 0 < deployment_mean <= 1:
        raise ValueError('deployment_mean deve essere in (0, 1]')
    # Mutually exclusive: at most one service deployed at any instant.
    rate = min(random.expovariate(1.0 / deployment_mean), 1.0)
    if random.random() < reg_up_probability:
        epsilon = [rate, 0.0]
    else:
        epsilon = [0.0, rate]
    return DeploymentScenario(float(bitcoin_price), float(electricity_price),
                              epsilon, [float(reg_up_price), float(reg_down_price)])
