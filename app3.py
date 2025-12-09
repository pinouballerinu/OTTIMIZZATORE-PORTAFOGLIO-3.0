"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║              OTTIMIZZATORE PORTAFOGLIO - Streamlit Version                    ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""

import subprocess
import sys

def install_packages():
    packages = ['yfinance', 'PyPortfolioOpt', 'seaborn', 'streamlit', 'plotly']
    for package in packages:
        try:
            __import__(package.lower().replace('-', '_').replace('pyportfolioopt', 'pypfopt'))
        except ImportError:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package, '-q'])

install_packages()

import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta
from pypfopt import expected_returns, risk_models, EfficientFrontier, EfficientSemivariance, HRPOpt
from scipy.optimize import minimize, Bounds
import warnings
warnings.filterwarnings('ignore')

# ================================================================================
# CONFIGURAZIONE PAGINA STREAMLIT
# ================================================================================
st.set_page_config(
    page_title="Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================================================================
# COSTANTI
# ================================================================================
BENCHMARK_CANDIDATES = [
    {'ticker': 'SPY', 'name': 'S&P 500'},
    {'ticker': 'QQQ', 'name': 'NASDAQ 100'},
    {'ticker': 'VTI', 'name': 'Total US'},
    {'ticker': 'XLK', 'name': 'Tech SPDR'},
    {'ticker': 'SMH', 'name': 'Semiconductor'},
    {'ticker': 'VUG', 'name': 'Growth'},
]

DEFAULT_SECTOR_MAP = {
    'SXLK': 'Technology', 'XDWT': 'Technology', 'XLK': 'Technology', 'VGT': 'Technology', 'IYW': 'Technology',
    'CSNDX': 'NASDAQ', 'NQSE': 'NASDAQ', 'QQQ': 'NASDAQ', 'TQQQ': 'NASDAQ',
    'AIQ': 'AI', 'WTAI': 'AI', 'BOTZ': 'AI', 'ROBO': 'AI', 'IRBO': 'AI',
    'SMH': 'Semiconductor', 'SOXX': 'Semiconductor', 'FTXL': 'Semiconductor', 'HNSC': 'Semiconductor', 'PSI': 'Semiconductor',
    'WTEC': 'Cloud', 'SKYY': 'Cloud', 'CLOU': 'Cloud', 'XNGI': 'Cloud', 'WCLD': 'Cloud',
    'SIXG': 'EmergingTech', 'QTUM': 'EmergingTech', 'ARKQ': 'EmergingTech', 'ARKG': 'EmergingTech',
    'CTEK': 'CleanEnergy', 'ICLN': 'CleanEnergy', 'TAN': 'CleanEnergy', 'QCLN': 'CleanEnergy',
    'SEME': 'EmergingMarkets', 'EEM': 'EmergingMarkets', 'VWO': 'EmergingMarkets', 'IEMG': 'EmergingMarkets',
    'CIBR': 'Cybersecurity', 'HACK': 'Cybersecurity', 'BUG': 'Cybersecurity',
    'FINX': 'Fintech', 'ARKF': 'Fintech',
    'IBB': 'HealthTech', 'XBI': 'HealthTech',
}

DEFAULT_SECTOR_LIMITS = {
    'Technology': 0.35, 'NASDAQ': 0.30, 'AI': 0.25, 'Semiconductor': 0.30, 'Cloud': 0.25,
    'EmergingTech': 0.20, 'CleanEnergy': 0.20, 'EmergingMarkets': 0.15, 'Cybersecurity': 0.20,
    'Fintech': 0.15, 'HealthTech': 0.20, 'Other': 0.25,
}

DEFAULT_ETFS = ['SXLK', 'XDWT', 'CSNDX', 'WTEC', 'NQSE', 'AIQ', 'WTAI', 'XNGI', 'SIXG', 'SEME', 'SMH', 'QTUM', 'FTXL', 'CTEK', 'HNSC']


# ================================================================================
# CLASSI
# ================================================================================
class BenchmarkAnalyzer:
    def __init__(self, start_date, end_date, risk_free_rate=0.02):
        self.start_date, self.end_date, self.risk_free_rate = start_date, end_date, risk_free_rate
        self.benchmark_prices, self.benchmark_returns, self.benchmark_metrics, self.best_benchmark = {}, {}, {}, None

    def download_benchmark_data(self, ticker):
        if ticker in self.benchmark_prices: return True
        try:
            data = yf.Ticker(ticker).history(start=self.start_date, end=self.end_date, auto_adjust=True)
            if data.empty or len(data) < 50: return False
            prices = data['Close'].squeeze()
            prices.index = pd.to_datetime(prices.index.tz_localize(None) if prices.index.tz else prices.index).normalize()
            weekly = prices.resample('W').last().dropna()
            if isinstance(weekly, pd.DataFrame): weekly = weekly.squeeze()
            self.benchmark_prices[ticker] = weekly
            self.benchmark_returns[ticker] = weekly.pct_change().dropna() * 100
            return len(self.benchmark_returns[ticker]) >= 20
        except: return False

    def calculate_metrics(self, ticker):
        if not self.download_benchmark_data(ticker): return None
        ret, prices = self.benchmark_returns[ticker], self.benchmark_prices[ticker]
        mu = float(expected_returns.mean_historical_return(pd.DataFrame({ticker: prices}), frequency=52).iloc[0]) * 100
        rd = ret / 100
        vol = float(rd.std() * np.sqrt(52) * 100)
        excess = mu - self.risk_free_rate * 100
        sharpe = excess / vol if vol > 0 else 0
        ds = rd[rd < self.risk_free_rate/52]
        dd = float(np.sqrt(((ds - self.risk_free_rate/52)**2).mean()) * np.sqrt(52) * 100) if len(ds) > 0 else vol * 0.7
        sortino = excess / dd if dd > 0 else 0
        cum = (1 + rd).cumprod()
        mdd = float(abs(((cum - cum.expanding().max()) / cum.expanding().max()).min()) * 100)
        self.benchmark_metrics[ticker] = {
            'ticker': ticker, 'mean_return': mu, 'volatility': vol, 'sharpe': sharpe,
            'sortino': sortino, 'max_drawdown': mdd, 'calmar': mu/mdd if mdd > 0 else 0
        }
        return self.benchmark_metrics[ticker]

    def find_best(self, port_returns, port_metrics):
        results = []
        for b in BENCHMARK_CANDIDATES:
            m = self.calculate_metrics(b['ticker'])
            if not m: continue
            br = self.benchmark_returns[b['ticker']].copy()
            pr = port_returns.copy()
            pr.index = pd.to_datetime(pr.index).normalize()
            br.index = pd.to_datetime(br.index).normalize()
            common = pr.index.intersection(br.index)
            if len(common) < 20: continue
            corr = float(pr.loc[common].corr(br.loc[common]))
            te = float((pr.loc[common] - br.loc[common]).std() * np.sqrt(52))
            cov = np.cov(pr.loc[common]/100, br.loc[common]/100)
            beta = cov[0,1]/cov[1,1] if cov[1,1] > 0 else 1.0
            score = corr * 0.5 + (1/(1+te/10)) * 0.35 + (1/(1+abs(m['volatility']-port_metrics['vol'])/10)) * 0.15
            results.append({**m, 'name': b['name'], 'correlation': corr, 'tracking_error': te, 'beta': beta, 'score': score})
        if not results: return None
        self.best_benchmark = max(results, key=lambda x: x['score'])
        return self.best_benchmark


class PortfolioOptimizer:
    def __init__(self, tickers, start_date='2020-01-01', end_date=None, min_weight=0.01, 
                 risk_free_rate=0.02, max_concentration=0.25,
                 sector_map=None, sector_limits=None, target_volatility=None):
        self.tickers = [t.upper() for t in tickers]
        self.n_assets = len(tickers)
        self.start_date, self.end_date = start_date, end_date or datetime.today().strftime('%Y-%m-%d')
        self.min_weight = min_weight
        self.max_concentration = max_concentration
        self.risk_free_rate = risk_free_rate
        self.prices = self.returns = self.mu = self.S = None
        self.bench = BenchmarkAnalyzer(start_date, self.end_date, risk_free_rate)
        self.best_benchmark = None
        self.results = {}
        self.sector_map = sector_map if sector_map else DEFAULT_SECTOR_MAP.copy()
        if sector_limits is False:
            self.sector_limits = None
            self.use_sector_constraints = False
        elif sector_limits is None:
            self.sector_limits = DEFAULT_SECTOR_LIMITS.copy()
            self.use_sector_constraints = True
        else:
            self.sector_limits = sector_limits
            self.use_sector_constraints = True
        self.target_volatility = target_volatility
        self.use_volatility_constraint = target_volatility is not None

    def download_data(self, progress_bar=None):
        all_data = {}
        for i, t in enumerate(self.tickers):
            if progress_bar: progress_bar.progress((i+1)/len(self.tickers), f"Scaricando {t}...")
            try:
                data = yf.Ticker(t).history(start=self.start_date, end=self.end_date, auto_adjust=True)
                if data.empty or len(data) < 50:
                    for sfx in ['.L', '.DE', '.MI']:
                        try:
                            data = yf.Ticker(t + sfx).history(start=self.start_date, end=self.end_date, auto_adjust=True)
                            if not data.empty and len(data) >= 50: break
                        except: continue
                if data.empty or len(data) < 50: continue
                prices = data['Close'].squeeze()
                prices.index = pd.to_datetime(prices.index.tz_localize(None) if prices.index.tz else prices.index).normalize()
                all_data[t] = prices
            except: pass
        self.tickers = list(all_data.keys())
        self.n_assets = len(self.tickers)
        if self.n_assets < 2: return False
        df = pd.DataFrame(all_data).ffill(limit=5).bfill(limit=5).dropna()
        self.prices = df.resample('W').last().dropna()
        self.returns = self.prices.pct_change().dropna() * 100
        self.mu = expected_returns.mean_historical_return(self.prices, frequency=52)
        self.S = risk_models.sample_cov(self.prices, frequency=52)
        return True

    def _build_sector_mapper(self):
        return {t: self.sector_map.get(t, 'Other') for t in self.tickers}

    def _get_active_sectors(self):
        sector_mapper = self._build_sector_mapper()
        sectors = {}
        for ticker, sector in sector_mapper.items():
            if sector not in sectors: sectors[sector] = []
            sectors[sector].append(ticker)
        return sectors

    def _apply_sector_constraints(self, ef):
        if not self.use_sector_constraints: return ef
        sector_mapper = self._build_sector_mapper()
        sector_lower, sector_upper = {}, {}
        for sector in set(sector_mapper.values()):
            sector_lower[sector] = 0
            sector_upper[sector] = self.sector_limits.get(sector, self.sector_limits.get('Other', 1.0))
        try: ef.add_sector_constraints(sector_mapper, sector_lower, sector_upper)
        except: pass
        return ef

    def stats(self, w):
        pr = (self.returns * w).sum(axis=1) / 100
        tot = (1 + pr).prod()
        n = len(pr) / 52
        ret = (tot ** (1/n) - 1) * 100 if n > 0 else 0
        vol = float(pr.std() * np.sqrt(52) * 100)
        excess = ret - self.risk_free_rate * 100
        sharpe = excess / vol if vol > 0 else 0
        ds = pr[pr < self.risk_free_rate/52]
        dd = float(np.sqrt(((ds - self.risk_free_rate/52)**2).mean()) * np.sqrt(52) * 100) if len(ds) > 0 else vol * 0.7
        sortino = excess / dd if dd > 0 else 0
        cum = (1 + pr).cumprod()
        mdd = float(abs(((cum - cum.expanding().max()) / cum.expanding().max()).min()) * 100)
        return {'ret': ret, 'vol': vol, 'sharpe': sharpe, 'sortino': sortino, 'mdd': mdd, 'calmar': ret/mdd if mdd > 0 else 0}

    def optimize_max_sharpe(self):
        ef = EfficientFrontier(self.mu, self.S, weight_bounds=(self.min_weight, self.max_concentration))
        if self.use_sector_constraints: ef = self._apply_sector_constraints(ef)
        if self.use_volatility_constraint:
            try: ef.efficient_risk(target_volatility=self.target_volatility)
            except:
                ef = EfficientFrontier(self.mu, self.S, weight_bounds=(self.min_weight, self.max_concentration))
                if self.use_sector_constraints: ef = self._apply_sector_constraints(ef)
                ef.max_sharpe(risk_free_rate=self.risk_free_rate)
        else: ef.max_sharpe(risk_free_rate=self.risk_free_rate)
        w = np.array([ef.clean_weights().get(t, 0) for t in self.tickers])
        self.results['sharpe'] = {'weights': w, **self.stats(w)}
        return w

    def optimize_max_sortino(self):
        es = EfficientSemivariance(self.mu, self.prices.pct_change().dropna(), frequency=52, 
                                    weight_bounds=(self.min_weight, self.max_concentration))
        if self.use_sector_constraints: es = self._apply_sector_constraints(es)
        if self.use_volatility_constraint:
            try: es.efficient_risk(target_semideviation=self.target_volatility * 0.8)
            except:
                es = EfficientSemivariance(self.mu, self.prices.pct_change().dropna(), frequency=52,
                                           weight_bounds=(self.min_weight, self.max_concentration))
                if self.use_sector_constraints: es = self._apply_sector_constraints(es)
                es.max_quadratic_utility(risk_aversion=1)
        else: es.max_quadratic_utility(risk_aversion=1)
        w = np.array([es.clean_weights().get(t, 0) for t in self.tickers])
        self.results['sortino'] = {'weights': w, **self.stats(w)}
        return w

    def optimize_risk_parity(self):
        cov = self.S.values * 10000
        cov_annual = self.S.values
        def obj(w):
            pv = np.sqrt(w.T @ cov @ w)
            if pv < 1e-10: return 1e10
            rc = w * (cov @ w) / pv
            return np.sum((rc - pv/self.n_assets)**2)
        iv = 1 / np.sqrt(np.diag(cov))
        init = iv / iv.sum()
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        if self.use_sector_constraints:
            for sector, tickers_in_sector in self._get_active_sectors().items():
                max_weight = self.sector_limits.get(sector, self.sector_limits.get('Other', 1.0))
                indices = [self.tickers.index(t) for t in tickers_in_sector if t in self.tickers]
                if indices:
                    constraints.append({'type': 'ineq', 'fun': lambda w, idx=indices, mw=max_weight: mw - np.sum(w[idx])})
        if self.use_volatility_constraint:
            constraints.append({'type': 'ineq', 'fun': lambda w: self.target_volatility**2 - (w.T @ cov_annual @ w)})
        res = minimize(obj, init, method='SLSQP', 
                      bounds=Bounds([self.min_weight]*self.n_assets, [self.max_concentration]*self.n_assets),
                      constraints=constraints)
        w = res.x
        self.results['rp'] = {'weights': w, **self.stats(w)}
        return w

    def optimize_hrp(self):
        hrp = HRPOpt(self.prices.pct_change().dropna())
        hrp.optimize()
        w = np.array([hrp.clean_weights().get(t, 0) for t in self.tickers])
        if self.use_volatility_constraint:
            port_vol = np.sqrt(w.T @ self.S.values @ w)
            if port_vol > self.target_volatility:
                w = w * (self.target_volatility / port_vol)
                w = w / w.sum()
        self.results['hrp'] = {'weights': w, **self.stats(w)}
        return w

    def find_benchmark(self):
        eq = np.array([1/self.n_assets] * self.n_assets)
        pr = (self.returns * eq).sum(axis=1)
        s = self.stats(eq)
        self.best_benchmark = self.bench.find_best(pr, {'vol': s['vol'], 'ret': s['ret']})

    def calc_bench_metrics(self):
        if not self.best_benchmark: return
        br = self.bench.benchmark_returns[self.best_benchmark['ticker']].copy()
        br.index = pd.to_datetime(br.index).normalize()
        for name, data in self.results.items():
            pr = (self.returns * data['weights']).sum(axis=1)
            pr.index = pd.to_datetime(pr.index).normalize()
            common = pr.index.intersection(br.index)
            if len(common) < 20: continue
            pa, ba = pr.loc[common], br.loc[common]
            cov = np.cov(pa/100, ba/100)
            beta = cov[0,1]/cov[1,1] if cov[1,1] > 0 else 1.0
            te = float((pa - ba).std() * np.sqrt(52))
            n = len(pa)/52
            pc = ((1+pa/100).prod()**(1/n)-1)*100
            bc = ((1+ba/100).prod()**(1/n)-1)*100
            alpha = pc - bc
            ir = alpha/te if te > 0 else 0
            treynor = (data['ret'] - self.risk_free_rate * 100) / beta if beta != 0 else 0
            calmar = data['ret'] / data['mdd'] if data['mdd'] > 0 else 0
            self.results[name].update({'beta': beta, 'te': te, 'alpha': alpha, 'ir': ir, 'treynor': treynor, 'calmar': calmar, 'n_weeks': len(common)})

    def get_frontier_points(self, n_points=30):
        pts = []
        for t in np.linspace(float(self.mu.min()), float(self.mu.max()), n_points):
            try:
                ef = EfficientFrontier(self.mu, self.S, weight_bounds=(self.min_weight, self.max_concentration))
                ef.efficient_return(t)
                w = np.array([ef.clean_weights().get(tk, 0) for tk in self.tickers])
                s = self.stats(w)
                pts.append((s['vol'], s['ret'], s['sharpe']))
            except: pass
        return pts

    def run_all(self, progress_bar=None):
        if progress_bar: progress_bar.progress(0.1, "Scaricando dati...")
        if not self.download_data(progress_bar): return False
        if progress_bar: progress_bar.progress(0.4, "Ottimizzando Max Sharpe...")
        self.optimize_max_sharpe()
        if progress_bar: progress_bar.progress(0.5, "Ottimizzando Max Sortino...")
        self.optimize_max_sortino()
        if progress_bar: progress_bar.progress(0.6, "Ottimizzando Risk Parity...")
        self.optimize_risk_parity()
        if progress_bar: progress_bar.progress(0.7, "Ottimizzando HRP...")
        self.optimize_hrp()
        if progress_bar: progress_bar.progress(0.8, "Cercando benchmark...")
        self.find_benchmark()
        if progress_bar: progress_bar.progress(0.9, "Calcolando metriche...")
        self.calc_bench_metrics()
        if progress_bar: progress_bar.progress(1.0, "Completato!")
        return True


# ================================================================================
# FUNZIONI GRAFICI PLOTLY
# ================================================================================
def plot_frontier_plotly(opt):
    pts = opt.get_frontier_points()
    if not pts: return None
    v, r, sh = zip(*pts)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v, y=r, mode='markers', marker=dict(size=8, color=sh, colorscale='Viridis', showscale=True, colorbar=dict(title='Sharpe')), name='Frontiera'))
    colors = {'sharpe': '#2ecc71', 'sortino': '#9b59b6', 'rp': '#f39c12', 'hrp': '#00bcd4'}
    symbols = {'sharpe': 'star', 'sortino': 'pentagon', 'rp': 'diamond', 'hrp': 'hexagon'}
    for name, data in opt.results.items():
        fig.add_trace(go.Scatter(x=[data['vol']], y=[data['ret']], mode='markers', marker=dict(size=20, color=colors.get(name, 'gray'), symbol=symbols.get(name, 'circle'), line=dict(width=2, color='black')), name=name.upper()))
    fig.update_layout(title='Frontiera Efficiente', xaxis_title='Volatilità (%)', yaxis_title='Rendimento (%)', height=500)
    return fig

def plot_cumulative_plotly(opt):
    fig = go.Figure()
    norm = opt.prices / opt.prices.iloc[0] * 100
    colors = {'sharpe': '#2ecc71', 'sortino': '#9b59b6', 'rp': '#f39c12', 'hrp': '#00bcd4'}
    for name, data in opt.results.items():
        vals = (norm * data['weights']).sum(axis=1)
        fig.add_trace(go.Scatter(x=vals.index, y=vals.values, mode='lines', name=name.upper(), line=dict(color=colors.get(name, 'gray'), width=2)))
    if opt.best_benchmark and opt.best_benchmark['ticker'] in opt.bench.benchmark_prices:
        bp = opt.bench.benchmark_prices[opt.best_benchmark['ticker']]
        common = norm.index.intersection(bp.index)
        if len(common) > 0:
            bench_norm = bp.loc[common]/bp.loc[common].iloc[0]*100
            fig.add_trace(go.Scatter(x=common, y=bench_norm.values, mode='lines', name=f"Bench: {opt.best_benchmark['ticker']}", line=dict(color='blue', dash='dash', width=2)))
    fig.add_hline(y=100, line_dash="dot", line_color="gray")
    fig.update_layout(title='Rendimenti Cumulativi (Base 100€)', xaxis_title='Data', yaxis_title='Valore (€)', height=500)
    return fig

def plot_allocation_plotly(opt):
    fig = make_subplots(rows=1, cols=4, subplot_titles=[n.upper() for n in opt.results.keys()])
    colors = {'sharpe': '#2ecc71', 'sortino': '#9b59b6', 'rp': '#f39c12', 'hrp': '#00bcd4'}
    for idx, (name, data) in enumerate(opt.results.items(), 1):
        si = np.argsort(data['weights'])[::-1]
        tks = [opt.tickers[i] for i in si if data['weights'][i] > 0.005]
        wts = [data['weights'][i]*100 for i in si if data['weights'][i] > 0.005]
        fig.add_trace(go.Bar(y=tks, x=wts, orientation='h', marker_color=colors.get(name, 'gray'), name=name.upper(), showlegend=False), row=1, col=idx)
    fig.update_layout(height=400, title_text='Allocazioni per Strategia')
    return fig

def plot_drawdown_plotly(opt):
    fig = go.Figure()
    colors = {'sharpe': '#2ecc71', 'sortino': '#9b59b6', 'rp': '#f39c12', 'hrp': '#00bcd4'}
    for name, data in opt.results.items():
        pr = (opt.returns * data['weights']).sum(axis=1)/100
        cum = (1+pr).cumprod()
        dd = (cum - cum.expanding().max())/cum.expanding().max()*100
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, mode='lines', fill='tozeroy', name=f"{name.upper()} (Max: {dd.min():.1f}%)", line=dict(color=colors.get(name, 'gray'))))
    fig.update_layout(title='Drawdown nel Tempo', xaxis_title='Data', yaxis_title='Drawdown (%)', height=400)
    return fig

def plot_risk_return_map(opt):
    if not opt.best_benchmark: return None
    fig = go.Figure()
    b = opt.best_benchmark
    fig.add_trace(go.Scatter(x=[0], y=[opt.risk_free_rate*100], mode='markers', marker=dict(size=15, color='gray', symbol='square'), name=f'Risk-Free ({opt.risk_free_rate*100:.1f}%)'))
    fig.add_trace(go.Scatter(x=[b['volatility']], y=[b['mean_return']], mode='markers+text', marker=dict(size=25, color='blue', symbol='x'), name=f"BENCHMARK ({b['ticker']})", text=[f"{b['ticker']}<br>Sharpe: {b['sharpe']:.2f}"], textposition='top right'))
    if b['sharpe'] > 0:
        vol_range = np.linspace(0, max(b['volatility'] * 1.5, 40), 100)
        cml_returns = opt.risk_free_rate * 100 + b['sharpe'] * vol_range
        fig.add_trace(go.Scatter(x=vol_range, y=cml_returns, mode='lines', line=dict(color='blue', dash='dash'), name=f"CML (Sharpe={b['sharpe']:.2f})"))
    colors = {'sharpe': '#2ecc71', 'sortino': '#9b59b6', 'rp': '#f39c12', 'hrp': '#00bcd4'}
    symbols = {'sharpe': 'star', 'sortino': 'pentagon', 'rp': 'diamond', 'hrp': 'hexagon'}
    for name, data in opt.results.items():
        treynor_str = f"<br>Treynor: {data.get('treynor', 0):.2f}" if 'treynor' in data else ""
        fig.add_trace(go.Scatter(x=[data['vol']], y=[data['ret']], mode='markers+text', marker=dict(size=20, color=colors.get(name), symbol=symbols.get(name), line=dict(width=2, color='black')), name=name.upper(), text=[f"{name.upper()}<br>Sharpe: {data['sharpe']:.2f}{treynor_str}"], textposition='top right'))
    fig.update_layout(title='Mappa Risk-Return vs Benchmark', xaxis_title='Volatilità (%)', yaxis_title='Rendimento (%)', height=550)
    return fig


# ================================================================================
# INTERFACCIA STREAMLIT
# ================================================================================
def main():
    st.title("📈 Portfolio Optimizer")
    st.markdown("**Ottimizzazione avanzata con 4 strategie: Max Sharpe, Max Sortino, Risk Parity, HRP**")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configurazione")
        
        # Input ETF
        st.subheader("📊 ETF da analizzare")
        etf_input = st.text_area("Inserisci ticker (uno per riga)", value="\n".join(DEFAULT_ETFS), height=200)
        tickers = [t.strip().upper() for t in etf_input.split('\n') if t.strip()]
        
        st.subheader("📅 Periodo")
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Da", value=datetime(2022, 1, 1))
        with col2:
            end_date = st.date_input("A", value=datetime.today())
        
        st.subheader("⚖️ Vincoli Base")
        min_weight = st.slider("Peso minimo (%)", 0, 10, 1) / 100
        max_concentration = st.slider("Peso massimo (%)", 10, 50, 25) / 100
        risk_free_rate = st.slider("Risk-Free Rate (%)", 0.0, 6.0, 3.7, 0.1) / 100
        
        st.subheader("🔒 Vincoli Avanzati")
        use_sector = st.checkbox("Vincoli settoriali", value=True)
        use_vol_cap = st.checkbox("Volatility Cap", value=True)
        vol_cap = st.slider("Max Volatilità (%)", 10, 40, 22) / 100 if use_vol_cap else None
        
        run_btn = st.button("🚀 Esegui Ottimizzazione", type="primary", use_container_width=True)
    
    # Main area
    if run_btn and len(tickers) >= 2:
        progress = st.progress(0, "Inizializzazione...")
        
        opt = PortfolioOptimizer(
            tickers=tickers,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d'),
            min_weight=min_weight,
            max_concentration=max_concentration,
            risk_free_rate=risk_free_rate,
            sector_limits=DEFAULT_SECTOR_LIMITS if use_sector else False,
            target_volatility=vol_cap
        )
        
        success = opt.run_all(progress)
        
        if success:
            st.success(f"✅ Analisi completata! {len(opt.returns)} settimane di dati per {opt.n_assets} ETF")
            
            # Tabs principali
            tab1, tab2, tab3, tab4 = st.tabs(["📊 Metriche", "📈 Grafici", "🎯 Allocazioni", "📋 Dettagli"])
            
            with tab1:
                st.subheader("Performance delle Strategie")
                metrics_data = []
                for name, data in opt.results.items():
                    metrics_data.append({
                        'Strategia': name.upper(),
                        'Rendimento (%)': f"{data['ret']:.2f}",
                        'Volatilità (%)': f"{data['vol']:.2f}",
                        'Max Drawdown (%)': f"{data['mdd']:.2f}",
                        'Sharpe': f"{data['sharpe']:.3f}",
                        'Sortino': f"{data['sortino']:.3f}",
                        'Calmar': f"{data.get('calmar', 0):.3f}"
                    })
                st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)
                
                if opt.best_benchmark:
                    st.subheader(f"Metriche vs Benchmark ({opt.best_benchmark['ticker']})")
                    bench_data = []
                    for name, data in opt.results.items():
                        if 'beta' in data:
                            bench_data.append({
                                'Strategia': name.upper(),
                                'Beta': f"{data['beta']:.3f}",
                                'Alpha (%)': f"{data['alpha']:+.2f}",
                                'Tracking Error (%)': f"{data['te']:.2f}",
                                'Info Ratio': f"{data['ir']:.3f}",
                                'Treynor': f"{data.get('treynor', 0):.3f}"
                            })
                    st.dataframe(pd.DataFrame(bench_data), use_container_width=True, hide_index=True)
            
            with tab2:
                col1, col2 = st.columns(2)
                with col1:
                    fig_frontier = plot_frontier_plotly(opt)
                    if fig_frontier: st.plotly_chart(fig_frontier, use_container_width=True)
                with col2:
                    fig_rr = plot_risk_return_map(opt)
                    if fig_rr: st.plotly_chart(fig_rr, use_container_width=True)
                
                fig_cum = plot_cumulative_plotly(opt)
                st.plotly_chart(fig_cum, use_container_width=True)
                
                fig_dd = plot_drawdown_plotly(opt)
                st.plotly_chart(fig_dd, use_container_width=True)
            
            with tab3:
                fig_alloc = plot_allocation_plotly(opt)
                st.plotly_chart(fig_alloc, use_container_width=True)
                
                st.subheader("Pesi per Strategia")
                weights_df = pd.DataFrame({name.upper(): [f"{w*100:.2f}%" for w in data['weights']] for name, data in opt.results.items()}, index=opt.tickers)
                st.dataframe(weights_df, use_container_width=True)
            
            with tab4:
                st.subheader("ETF Analizzati")
                etf_info = []
                for i, t in enumerate(opt.tickers):
                    etf_info.append({
                        'Ticker': t,
                        'Settore': opt.sector_map.get(t, 'Other'),
                        'Rend. Atteso (%)': f"{float(opt.mu[t])*100:.2f}",
                        'Volatilità (%)': f"{float(np.sqrt(opt.S.loc[t,t]))*100:.2f}"
                    })
                st.dataframe(pd.DataFrame(etf_info), use_container_width=True, hide_index=True)
                
                if opt.best_benchmark:
                    st.subheader("Benchmark Selezionato")
                    b = opt.best_benchmark
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Ticker", b['ticker'])
                    col2.metric("Rendimento", f"{b['mean_return']:.2f}%")
                    col3.metric("Sharpe", f"{b['sharpe']:.3f}")
            
            # Download CSV
            csv_data = []
            for i, t in enumerate(opt.tickers):
                row = {'ETF': t, 'Rend_%': float(opt.mu[t])*100, 'Vol_%': float(np.sqrt(opt.S.loc[t,t]))*100}
                for name, data in opt.results.items():
                    row[f'{name.upper()}_%'] = data['weights'][i]*100
                csv_data.append(row)
            csv_df = pd.DataFrame(csv_data)
            st.download_button("📥 Scarica risultati CSV", csv_df.to_csv(index=False), "portfolio_results.csv", "text/csv")
        else:
            st.error("❌ Errore: servono almeno 2 ETF con dati sufficienti!")
    
    elif run_btn:
        st.warning("⚠️ Inserisci almeno 2 ticker ETF!")
    
    # Info footer
    with st.expander("ℹ️ Informazioni sulle strategie"):
        st.markdown("""
        **MAX SHARPE**: Massimizza il rapporto rendimento/rischio totale (Mean-Variance di Markowitz)
        
        **MAX SORTINO**: Come Sharpe ma considera solo il rischio di ribasso (downside risk)
        
        **RISK PARITY**: Ogni asset contribuisce ugualmente al rischio totale del portafoglio
        
        **HRP**: Hierarchical Risk Parity - allocazione robusta basata su clustering gerarchico
        """)


if __name__ == "__main__":
    main()