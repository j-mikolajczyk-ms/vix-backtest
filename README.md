# Test historyczny strategii VIX-R i K

Kod do pracy magisterskiej o rebalancingu portfela sektorowych funduszy ETF na podstawie indeksu VIX (2005-2025).

## Jak uruchomić

1. Instalacja bibliotek: `pip install -r requirements.txt`
2. Uruchomienie: `python vix_backtest.py` (około 20 sekund)

Program sam pobiera dane z Yahoo Finance i zapisuje je w folderze `dane`. Robi to tylko raz. Yahoo Finance czasem poprawia dawne ceny, dlatego wyniki po nowym pobraniu mogą się minimalnie różnić.

## Części kodu

1. Ustawienia
2. Dane
3. Dni przebudowy
4. Silnik portfela
5. Miary
6. Hipotezy
7. Statystyki opisowe i wykresy

## Warianty

Na początku pliku można zmienić `PROG` ('percentyl', 20 lub 40), `KARENCJA`, `KOSZT` i `KOSZT_PANIKA`. Program policzy wtedy wszystkie wyniki dla tych ustawień.

Tabele i wykresy są pokazywane na ekranie.
