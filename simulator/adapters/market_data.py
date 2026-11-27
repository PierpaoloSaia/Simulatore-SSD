from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import requests


def make_offline_dataset(path: Path, hours: int = 168, seed: int = 43):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    electricity = np.maximum(18, 72 + 32*np.sin(2*np.pi*t/24 - 0.9) + 13*np.sin(2*np.pi*t/168) + rng.normal(0, 10, hours))
    btc = 86500 + 4200*np.sin(2*np.pi*t/168 + 0.4) + 900*np.sin(2*np.pi*t/24) + rng.normal(0, 450, hours)
    pd.DataFrame({
        'timestamp': pd.date_range('2025-03-03', periods=hours, freq='h', tz='UTC').astype(str),
        'electricity_usd_mwh': electricity * 1.07,
        'btc_usd': btc,
    }).to_csv(path, index=False)


def load_offline(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=['timestamp']).sort_values('timestamp').reset_index(drop=True)


def download_real(start='2025-03-03', end='2025-03-10', zone='IT-Sicily') -> pd.DataFrame:
    """Download public hourly prices for the half-open UTC interval [start, end)."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    start_ts = start_ts.tz_localize('UTC') if start_ts.tzinfo is None else start_ts.tz_convert('UTC')
    end_ts = end_ts.tz_localize('UTC') if end_ts.tzinfo is None else end_ts.tz_convert('UTC')
    if end_ts <= start_ts:
        raise ValueError('La data --end deve essere successiva a --start.')
    # Alias comodo: Energy-Charts usa il codice di zona di mercato, non la regione amministrativa.
    zone_aliases = {'IT-Tuscany': 'IT-Centre-North', 'IT-Toscana': 'IT-Centre-North'}
    api_zone = zone_aliases.get(zone, zone)
    url = 'https://api.energy-charts.info/price'
    r = requests.get(url, params={'bzn': api_zone, 'start': start, 'end': end}, timeout=30)
    r.raise_for_status()
    obj = r.json()
    prices = obj.get('price') or obj.get('prices')
    unix = obj.get('unix_seconds') or obj.get('unixSeconds') or obj.get('timestamps')
    if not prices or not unix:
        raise RuntimeError('Energy-Charts non ha restituito prezzi orari riconoscibili per questa zona/periodo.')
    elec = pd.DataFrame({'timestamp': pd.to_datetime(unix, unit='s', utc=True), 'electricity_eur_mwh': prices})
    btc_url = 'https://api.binance.com/api/v3/klines'
    br = requests.get(btc_url, params={'symbol':'BTCUSDT','interval':'1h','startTime':int(pd.Timestamp(start,tz='UTC').timestamp()*1000),'endTime':int(pd.Timestamp(end,tz='UTC').timestamp()*1000),'limit':1000}, timeout=30)
    br.raise_for_status()
    candles = br.json()
    btc = pd.DataFrame({'timestamp':pd.to_datetime([x[0] for x in candles],unit='ms',utc=True),'btc_usd':[float(x[4]) for x in candles]})
    df = elec.merge(btc,on='timestamp',how='inner').dropna().sort_values('timestamp')
    # Alcune API includono anche l'ora di confine finale: applica esplicitamente
    # l'intervallo semiaperto [start, end), così una settimana contiene 168 ore.
    df = df[(df['timestamp'] >= start_ts) & (df['timestamp'] < end_ts)].copy()
    df['electricity_usd_mwh'] = df['electricity_eur_mwh'] * 1.08 # FX assumption; replace with observed FX for research-grade use.
    if df.empty:
        raise RuntimeError('Nessuna ora comune tra elettricità e BTC nel periodo selezionato.')
    return df[['timestamp','electricity_usd_mwh','btc_usd']].reset_index(drop=True)
