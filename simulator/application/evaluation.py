from simulator.domain.cost_model import calculate_cost
from simulator.domain.service_model import AncillaryService


def evaluate_profile(miners, profile, scenarios):
    """Profitto netto atteso della partecipazione ai servizi (= - costo paper).

    Non aggiunge il ricavo del mining non dispiegato: misura l'obiettivo di
    partecipazione ai servizi del modello, non il fatturato totale della flotta.
    """
    if not scenarios:
        raise ValueError('La lista degli scenari non può essere vuota.')
    total = 0.0
    for scenario in scenarios:
        services = [AncillaryService(name=n, price=p) for n, p in
                    zip(('Reg-up', 'Price-responsive'), scenario.service_prices)]
        total -= calculate_cost(miners, services, profile, scenario.epsilon,
                               scenario.bitcoin_price, scenario.electricity_price)
    return total / len(scenarios)
