# Laboratorio di Fisica

Librerie Python per l'analisi dei dati sperimentali nei laboratori universitari di fisica. Il primo modulo, `incertezze.py` (v1.1.0), comprende 27 funzioni pubbliche documentate in italiano.

## Utilizzo in Google Colab

Dopo la pubblicazione del repository pubblico `laboratorio-fisica` sul branch `main`:

```python
!wget -q -O incertezze.py https://raw.githubusercontent.com/caratozzolo2040688/laboratorio-fisica/main/incertezze.py
```

```python
import numpy as np
import incertezze as inc
print(inc.__version__)
help(inc.fluke_tensione_dc)
```

Dipendenze: NumPy e, per i fit, SciPy (normalmente già disponibili in Colab). Le funzioni usano unità SI: V, Ω, F, H, s, Hz.

## Metodi strumentali

- `conservativo` (predefinito): restituisce il semintervallo del limite strumentale, Δ.
- `uniforme`: restituisce l'incertezza standard Δ/√3, assumendo una distribuzione rettangolare dell'errore complessivo.

Un limite non è una deviazione standard. Per fit, chi-quadro e propagazione statistica usare incertezze standard; se si impiega il limite come sostituto conservativo, dichiararlo e non attribuire automaticamente al chi-quadro l'interpretazione probabilistica usuale.

```python
inc.fluke_tensione_dc(4.737)                    # limite in V
inc.fluke_tensione_dc(4.737, metodo='uniforme') # incertezza standard in V
inc.oscilloscopio_tensione(1.0, 0.2)           # 1 V, 200 mV/div: 0.056 V
inc.oscilloscopio_tempo(0.001, 200e-6)         # intervallo di 1 ms
inc.oscilloscopio_frequenza(1000, 200e-6)      # da periodo, al primo ordine
```

Il modello Keysight usa l'accuratezza del guadagno riferita al fondo scala e la specifica differenziale dei due cursori sullo stesso canale. Non rappresenta automaticamente le specifiche di ogni misura automatica. Indicare le scale reali e le portate effettive quando disponibili; quelle stimate sono solo approssimazioni. Il Fluke 45 è modellato in modalità MEDIUM. Per il ponte LCR indicare l'accuratezza effettiva secondo il manuale e le condizioni di misura.

## Funzioni statistiche, quantizzazione e fit

```python
V = [4.735, 4.737, 4.739, 4.736, 4.738]
inc.media(V)
inc.deviazione_standard(V)  # campionaria, N-1
inc.incertezza_media(V)      # s / sqrt(N), misure indipendenti
inc.incertezza_quantizzazione(inc.lsb_adc(5, 12))

# Fit lineare con incertezze standard note su y (non su x)
x = np.array([0, 1, 2, 3])
y = np.array([1.01, 2.99, 5.02, 7.00])
sigma = 0.02
par, cov = inc.fit_lineare(x, y, sigma, absolute_sigma=True)
print(par, np.sqrt(np.diag(cov)))
print(inc.chi_quadro_ridotto(y, inc.retta(x, *par), sigma, 2))
```

Per la propagazione: `propaga_incertezza` usa le derivate e le incertezze standard indipendenti oppure una matrice di covarianza; `propaga_limite` usa la somma dei contributi assoluti al primo ordine. I fit non includono incertezze su x né correlazioni tra osservazioni.

## Consultazione delle funzioni

```python
print(inc.__all__)
help(inc)
help(inc.oscilloscopio_tensione)
```

## Fonti e limiti

- [Keysight InfiniiVision 1000 X-Series, datasheet 5992-1965](https://www.keysight.com/us/en/assets/7018-05520/data-sheets/5992-1965.pdf)
- [Keysight Service Guide, p. 21](https://www.manualslib.com/manual/1496355/Keysight-Technologies-Infiniivision-1000-X-Series.html?page=21)
- [Fluke 45 Users Manual, appendice A](https://assets.fluke.com/manuals/45______umeng0400.pdf)
- [GW Instek LCR-800](https://www.gwinstek.com/en-global/products/detail/LCR-800)

Libreria didattica, ispirata al lavoro di Adriano Alagia (`signal_analisys/error.py`). Non sostituisce la calibrazione degli strumenti né un bilancio completo delle incertezze. Verificare le condizioni di validità delle specifiche prima dell'uso.
