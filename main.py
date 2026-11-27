from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from simulator.adapters.market_data import make_offline_dataset, load_offline, download_real
from simulator.application.engine import DEFAULT_MINERS, optimize_hourly_profiles
from simulator.application.evaluation import evaluate_profile
from simulator.adapters.reporting import save_outputs

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'alternative_week.csv'
RESULTS = ROOT / 'results'

def main():
    parser = argparse.ArgumentParser(description='Simulatore mining + servizi ancillari con SSD del paper Menati et al.')
    parser.add_argument('--real', action='store_true', help='Scarica dati pubblici (richiede Internet)')
    parser.add_argument('--start', default='2025-03-03')
    parser.add_argument('--end', default='2025-03-10', help='Fine esclusiva YYYY-MM-DD')
    parser.add_argument('--zone', default='IT-Sicily')
    parser.add_argument('--iterations', type=int, default=500)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--reg-up-price', type=float, default=35.0, help='Prezzo ipotizzato USD/MW/h; non dato osservato')
    parser.add_argument('--reg-down-price', type=float, default=30.0, help='Prezzo ipotizzato USD/MW/h; non dato osservato')
    parser.add_argument('--reg-up-probability', type=float, default=0.5, help='Probabilità ipotizzata di deployment Reg-up')
    parser.add_argument('--deployment-mean', type=float, default=0.5, help='Media ipotizzata del deployment rate, in (0,1]')
    args = parser.parse_args()
    if args.iterations < 1: parser.error('--iterations deve essere >= 1')
    if not 0 <= args.reg_up_probability <= 1: parser.error('--reg-up-probability deve essere tra 0 e 1')
    if not 0 < args.deployment_mean <= 1: parser.error('--deployment-mean deve essere in (0,1]')
    if args.real:
        print(f'ACQUISIZIONE DATI | Zona: {args.zone} | Intervallo: {args.start} → {args.end} (data finale esclusa)')
        try: df = download_real(args.start, args.end, args.zone)
        except Exception as exc: raise SystemExit(f'Errore nel download dei dati: {exc}')
        source = 'Energy-Charts electricity + Binance BTC; FX EUR/USD fixed assumption 1.08'
    else:
        if not DATA.exists(): make_offline_dataset(DATA)
        df = load_offline(DATA)
        source = 'synthetic_offline_dataset_not_real_market_data'
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)
    if len(df) < 2: raise SystemExit('Servono almeno due ore di dati.')
    if not np.isfinite(df[['electricity_usd_mwh','btc_usd']].to_numpy()).all(): raise SystemExit('I dati contengono valori non finiti.')
    profiles, fixed_profile, scenarios = optimize_hourly_profiles(
        df, iterations=args.iterations, seed=args.seed,
        reg_up_price=args.reg_up_price, reg_down_price=args.reg_down_price,
        reg_up_probability=args.reg_up_probability, deployment_mean=args.deployment_mean)
    # Profilo orario calcolato dall'SSD: i due servizi allocano tutta la flotta.
    print('')
    print('ALLOCazione ORARIA DELLA CAPACITÀ — SSD'.upper())
    print('=' * 88)
    hours = df['timestamp'].dt.hour.to_numpy()
    for hour in range(24):
        idx = np.where(hours == hour)[0]
        if len(idx) == 0:
            continue
        reg_up_mw = float(profiles[idx[0], 0])
        price_responsive_mw = float(profiles[idx[0], 1])
        print(f'{hour:02d}:00  |  Price-responsive {price_responsive_mw:7.2f} MW  |  Reg-up {reg_up_mw:7.2f} MW  |  Totale {reg_up_mw + price_responsive_mw:7.2f} MW')

    strategies = {'SSD': profiles,
                  'Fixed Profile': np.tile(fixed_profile, (len(df),1)),
                  '50%-50%': np.tile([125.0,125.0],(len(df),1))}
    profits = {name: np.array([evaluate_profile(DEFAULT_MINERS, list(prof), [sc])
                               for prof, sc in zip(profs, scenarios)])
               for name, profs in strategies.items()}
    hour_of_day = df.timestamp.dt.hour.to_numpy()
    avg_by_hour = {name: [float(np.mean(v[hour_of_day == h])) if np.any(hour_of_day == h) else None for h in range(24)] for name,v in profits.items()}
    RESULTS.mkdir(exist_ok=True)
    png = save_outputs(
        root=ROOT, results_dir=RESULTS, df=df, profits=profits,
        strategies=strategies, profiles=profiles, avg_by_hour=avg_by_hour,
        source=source, args=args, miners=DEFAULT_MINERS
    )
    print('\nRISULTATI ECONOMICI MEDI PER ORA')
    print('-' * 48)
    for name,v in profits.items(): print(f'{name:18s} | {np.mean(v):10.2f} USD/h')
    print(f'\nGrafico salvato: {png.relative_to(ROOT)}\nReport salvato: results/report.json\nCSV salvato: results/hourly_profits.csv')
if __name__=='__main__': main()
