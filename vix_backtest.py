import math
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
from scipy import stats

# USTAWIENIA
PROG = 'percentyl'
KARENCJA = 20           # Warianty: 10, 20, 40
KOSZT = 0.0010          # Warianty: 0, 0.0005, 0.0010, 0.0025
KOSZT_PANIKA = KOSZT    # Warianty: 0.0030, gdy VIX > 30

ETF = ['XLK', 'XLV', 'XLF', 'XLY', 'XLP', 'XLI', 'XLE', 'XLB', 'XLU', 'VNQ']
KAPITAL = 100000
PODOKRESY = [[2005, 2025], [2005, 2009], [2010, 2019], [2020, 2021], [2022, 2023], [2024, 2025]]

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs('dane', exist_ok=True)


def pokaz(tabela, nazwa):
    print('\n' + nazwa)
    print(tabela.round(4).to_string())


# DANE
def pobierz(ticker, data_od):
    plik = 'dane/' + ticker.replace('^', '') + '.csv'
    if not os.path.exists(plik):
        df = yf.download(ticker, start=data_od, end='2026-01-01', auto_adjust=False, multi_level_index=False)
        df.to_csv(plik)
    return pd.read_csv(plik, index_col=0, parse_dates=True)


daty = pobierz('SPY', '2004-12-01').loc['2004-12-31':'2025-12-31'].index
close = pd.DataFrame(index=daty)
open_adj = pd.DataFrame(index=daty)
for ticker in ETF + ['SPY']:
    df = pobierz(ticker, '2004-12-01').reindex(daty)
    assert (df > 0).all().all()
    close[ticker] = df['Adj Close']
    open_adj[ticker] = df['Open'] * df['Adj Close'] / df['Close']

vix_od_1990 = pobierz('^VIX', '1990-01-01')['Close']
vix = vix_od_1990.reindex(daty).ffill()
rf = pobierz('^IRX', '2004-12-01')['Close'].reindex(daty).ffill() / (100 * 252)
stopy = close.pct_change().dropna()

# DNI PRZEBUDOWY
if PROG == 'percentyl':
    prog = round(vix_od_1990.loc[:'2004-12-31'].quantile(0.95))
else:
    prog = PROG

dni_k = []
dni_kwartal = []
dni_vix = []
ostatnia = -1000

for i in range(2, len(daty)):
    if daty[i].year != daty[i - 1].year:
        dni_k.append(daty[i])
    if daty[i].quarter != daty[i - 1].quarter:
        dni_kwartal.append(daty[i])
    if vix.iloc[i - 1] > prog and vix.iloc[i - 2] <= prog and i - ostatnia >= KARENCJA:
        dni_vix.append(daty[i])
        ostatnia = i


# SILNIK PORTFELA
def symuluj(dni, fundusze):
    waga = 1 / len(fundusze)
    jednostki = pd.Series(0, index=fundusze)
    gotowka = KAPITAL
    suma_kosztow = 0
    historia = [KAPITAL]

    for i in range(1, len(daty)):
        if i == 1 or daty[i] in dni:
            ceny = open_adj[fundusze].iloc[i]
            if vix.iloc[i - 1] > 30:
                stawka = KOSZT_PANIKA
            else:
                stawka = KOSZT

            wartosc = (jednostki * ceny).sum() + gotowka
            koszt = 0
            for powtorzenie in range(3):
                nowe = np.floor(waga * (wartosc - koszt) / ceny)
                koszt = stawka * (abs(nowe - jednostki) * ceny).sum()
            gotowka = wartosc - koszt - (nowe * ceny).sum()

            while gotowka < 0:
                kupowane = nowe[nowe > jednostki].index
                nowe[kupowane[0]] = nowe[kupowane[0]] - 1
                koszt = stawka * (abs(nowe - jednostki) * ceny).sum()
                gotowka = wartosc - koszt - (nowe * ceny).sum()

            assert (abs(nowe * ceny / wartosc - waga) < 0.005).all()
            jednostki = nowe
            suma_kosztow = suma_kosztow + koszt

        historia.append((jednostki * close[fundusze].iloc[i]).sum() + gotowka)

    return pd.Series(historia, index=daty), suma_kosztow


# MIARY
def policz_miary(wartosc, rok_od, rok_do):
    poczatek = wartosc[wartosc.index.year < rok_od].index[-1]
    w = wartosc.loc[poczatek:str(rok_do)]
    r = w.pct_change().dropna()
    nadwyzka = r - rf.loc[r.index]
    cagr = (w.iloc[-1] / w.iloc[0]) ** (1 / (rok_do - rok_od + 1)) - 1

    obsuniecie = w / w.cummax() - 1
    mdd = obsuniecie.min()
    dolek = obsuniecie.idxmin()
    szczyt = w.loc[:dolek].idxmax()
    powrot = w.loc[dolek:][w.loc[dolek:] >= w[szczyt]]
    if len(powrot) > 0:
        czas_powrotu = w.index.get_loc(powrot.index[0]) - w.index.get_loc(szczyt)
    else:
        czas_powrotu = None

    spy = stopy['SPY'].loc[r.index]
    return {'Wartość końcowa': w.iloc[-1], 'Zysk netto': w.iloc[-1] - w.iloc[0], 'CAGR': cagr,
            'Odchylenie roczne': r.std() * math.sqrt(252), 'MDD': mdd, 'Czas powrotu': czas_powrotu,
            'Beta': r.cov(spy) / spy.var(), 'Sharpe': nadwyzka.mean() / nadwyzka.std() * math.sqrt(252),
            'Calmar': cagr / abs(mdd)}


przyklad = pd.Series([100, 120, 90, 121], index=pd.to_datetime(['2005-12-30', '2006-01-03', '2006-01-04', '2006-01-05']))
assert abs(policz_miary(przyklad, 2006, 2007)['MDD'] + 0.25) < 0.0001
assert abs(policz_miary(przyklad, 2006, 2007)['CAGR'] - 0.10) < 0.0001
assert len(dni_k) == 20

portfele = {'K': [dni_k, ETF],
            'VIX-R': [dni_vix, ETF],
            'Kup i trzymaj': [[], ETF],
            'Kwartalna': [dni_kwartal, ETF],
            'SPY': [[], ['SPY']]}

wartosci = {}
wiersze = []
for nazwa in portfele:
    dni = portfele[nazwa][0]
    wartosci[nazwa], koszty = symuluj(dni, portfele[nazwa][1])
    for okres in PODOKRESY:
        wiersz = {'Portfel': nazwa, 'Okres': str(okres[0]) + '-' + str(okres[1])}
        wiersz.update(policz_miary(wartosci[nazwa], okres[0], okres[1]))
        if okres == PODOKRESY[0]:
            wiersz['Przebudowy'] = len(dni)
            wiersz['Suma kosztów'] = koszty
        wiersze.append(wiersz)
miary = pd.DataFrame(wiersze).set_index(['Portfel', 'Okres'])

pokaz(miary.xs('2005-2025', level='Okres').T, 'Cały okres 2005-2025')
podokresy = miary.loc[['K', 'VIX-R']].drop('2005-2025', level='Okres')
pokaz(podokresy[['CAGR', 'Odchylenie roczne', 'MDD', 'Czas powrotu', 'Beta', 'Sharpe', 'Calmar']], 'Podokresy')


# HIPOTEZY
a = wartosci['VIX-R'].pct_change().dropna() - rf.loc[stopy.index]
b = wartosci['K'].pct_change().dropna() - rf.loc[stopy.index]
T = len(a)
sr1 = a.mean() / a.std()
sr2 = b.mean() / b.std()
ro = a.corr(b)
z = (sr1 - sr2) / math.sqrt((2 - 2 * ro + 0.5 * (sr1 ** 2 + sr2 ** 2) - sr1 * sr2 * ro ** 2) / T)
p = 2 * (1 - stats.norm.cdf(abs(z)))

np.random.seed(42)
a = a.values
b = b.values
roznice = []
for i in range(5000):
    numery = []
    for poczatek in np.random.randint(0, T, math.ceil(T / 20)):
        numery.extend(range(poczatek, poczatek + 20))
    numery = np.array(numery[:T]) % T
    roznice.append(a[numery].mean() / a[numery].std(ddof=1) - b[numery].mean() / b[numery].std(ddof=1))
roznice = np.array(roznice)
p_bootstrap = (abs(roznice - (sr1 - sr2)) >= abs(sr1 - sr2)).mean()

rok = math.sqrt(252)
pokaz(pd.Series({'Sharpe VIX-R': sr1 * rok, 'Sharpe K': sr2 * rok, 'Różnica': (sr1 - sr2) * rok, 'z': z, 'p-value': p,
                 'Bootstrap: dolna granica 95%': np.quantile(roznice, 0.025) * rok,
                 'Bootstrap: górna granica 95%': np.quantile(roznice, 0.975) * rok,
                 'Bootstrap: p-value': p_bootstrap}), 'Hipoteza 1')

epizody = []
poczatek = None
for i in range(1, len(daty)):
    if vix.iloc[i] > 30:
        if poczatek is None:
            poczatek = i
    elif poczatek is not None:
        ceny = close[ETF].iloc[poczatek - 1:i]
        wiersz = (ceny / ceny.cummax() - 1).min()
        wiersz['Początek'] = daty[poczatek].date()
        wiersz['Koniec'] = daty[i - 1].date()
        epizody.append(wiersz)
        poczatek = None
epizody = pd.DataFrame(epizody).set_index(['Początek', 'Koniec']).astype(float)

w, p = stats.wilcoxon(epizody['XLP'], epizody['XLK'])
pokaz(pd.Series({'Liczba epizodów': len(epizody), 'Średni spadek XLP': epizody['XLP'].mean(),
                 'Średni spadek XLK': epizody['XLK'].mean(),
                 'XLP spadł mniej (epizody)': (epizody['XLP'] > epizody['XLK']).sum(), 'W': w, 'p-value': p}), 'Hipoteza 2: test Wilcoxona')

X = pd.DataFrame({'SPY': stopy['SPY'], 'D': (vix.shift(1).loc[stopy.index] > 30).astype(int)})
X['D_SPY'] = X['D'] * X['SPY']
X = sm.add_constant(X)
bety = []
for etf in ETF:
    model = sm.OLS(stopy[etf], X).fit(cov_type='HAC', cov_kwds={'maxlags': 9})
    bety.append([etf, epizody[etf].mean(), model.params['SPY'], model.params['SPY'] + model.params['D_SPY'],
                 model.pvalues['D_SPY']])
bety = pd.DataFrame(bety, columns=['Fundusz', 'Średni spadek', 'Beta poza paniką', 'Beta w panice', 'p-value'])
bety = bety.set_index('Fundusz').sort_values('Średni spadek', ascending=False)
pokaz(bety, 'Hipoteza 2: spadki i beta sektorów')

panika = stopy[vix.loc[stopy.index] > 30]
spokoj = stopy[vix.loc[stopy.index] < 20]
wzrost = panika['SPY'].var() / spokoj['SPY'].var() - 1

wiersze = []
for metoda in ['pearson', 'po korekcie', 'spearman']:
    if metoda == 'spearman':
        kor1 = panika[ETF].corr('spearman')
        kor2 = spokoj[ETF].corr('spearman')
    else:
        kor1 = panika[ETF].corr()
        kor2 = spokoj[ETF].corr()
    if metoda == 'po korekcie':
        kor1 = kor1 / np.sqrt(1 + wzrost * (1 - kor1 ** 2))

    suma1 = 0
    suma2 = 0
    istotne = 0
    for i in range(10):
        for j in range(i + 1, 10):
            r1 = kor1.iloc[i, j]
            r2 = kor2.iloc[i, j]
            suma1 = suma1 + r1
            suma2 = suma2 + r2
            z1 = 0.5 * math.log((1 + r1) / (1 - r1))
            z2 = 0.5 * math.log((1 + r2) / (1 - r2))
            Z = (z1 - z2) / math.sqrt(1 / (len(panika) - 3) + 1 / (len(spokoj) - 3))
            if 2 * (1 - stats.norm.cdf(abs(Z))) < 0.05 and r1 > r2:
                istotne = istotne + 1
    wiersze.append([metoda, suma1 / 45, suma2 / 45, istotne])
pokaz(pd.DataFrame(wiersze, columns=['Metoda', 'Średnia VIX > 30', 'Średnia VIX < 20', 'Istotny wzrost (z 45 par)']), 'Hipoteza 3: test Fishera')

dr = {}
for nazwa, dane in [['cały okres', stopy], ['VIX < 20', spokoj], ['VIX > 30', panika]]:
    dr[nazwa] = dane[ETF].std().mean() / dane[ETF].mean(axis=1).std()
pokaz(pd.Series(dr), 'Wskaźnik dywersyfikacji')

# STATYSTYKI I WYKRESY
opis = (stopy * 100).describe().T[['mean', 'std', 'min', '50%', 'max']]
opis['skośność'] = stopy.skew()
opis['kurtoza'] = stopy.kurt()
pokaz(opis, 'Dzienne stopy zwrotu (w %)')
v = vix.loc[stopy.index]
opis_vix = v.describe()[['mean', 'std', 'min', '50%', 'max']]
opis_vix['próg'] = prog
opis_vix['sesje < 20'] = (v < 20).sum()
opis_vix['sesje 20-30'] = ((v >= 20) & (v <= 30)).sum()
opis_vix['sesje > 30'] = (v > 30).sum()
pokaz(opis_vix, 'Indeks VIX')

plt.rcParams['font.family'] = 'Times New Roman'

plt.figure(figsize=(10, 5))
plt.plot(v, color='gray', linewidth=0.8, label='VIX')
plt.axhline(20, color='green', linestyle='--', label='20 pkt')
plt.axhline(30, color='orange', linestyle='--', label='30 pkt')
plt.axhline(prog, color='red', label='próg sygnału')
plt.scatter(dni_vix, vix.shift(1).loc[dni_vix], color='red', s=20, zorder=3, label='sygnał przebudowy')
plt.legend()
plt.ylabel('VIX (pkt)')
plt.grid(alpha=0.3)

plt.figure(figsize=(13, 6))
for numer, tytul, dane in [[1, 'VIX < 20', spokoj], [2, 'VIX > 30', panika]]:
    plt.subplot(1, 2, numer)
    kor = dane[ETF].corr()
    plt.imshow(kor, cmap='YlOrRd', vmin=0, vmax=1)
    plt.xticks(range(10), ETF)
    plt.yticks(range(10), ETF)
    for i in range(10):
        for j in range(10):
            plt.text(j, i, str(round(kor.iloc[i, j], 2)).replace('.', ','), ha='center', va='center')
    plt.title(tytul)
plt.tight_layout()

plt.figure(figsize=(10, 5))
for nazwa in ['K', 'VIX-R', 'SPY']:
    plt.plot(wartosci[nazwa] / 1000, label=nazwa, linewidth=1)
plt.legend()
plt.ylabel('Wartość portfela (tys. USD)')
plt.grid(alpha=0.3)

plt.figure(figsize=(10, 5))
for nazwa in ['K', 'VIX-R', 'SPY']:
    plt.plot((wartosci[nazwa] / wartosci[nazwa].cummax() - 1) * 100, label=nazwa, linewidth=1)
plt.legend()
plt.ylabel('Obsunięcie kapitału (%)')
plt.grid(alpha=0.3)

plt.show()
