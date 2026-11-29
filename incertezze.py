"""Libreria per Laboratorio di Segnali e Sistemi, versione 2.1.

Unità SI: V, ohm, F, H, s, Hz. NumPy necessario. Per i fit usare le API originali nel notebook guida_fit.ipynb.
metodo='conservativo': restituisce il semintervallo del limite strumentale.
metodo='uniforme': restituisce il limite / sqrt(3), assumendo un errore uniforme.
Per Arduino R4, metodo='uniforme' combina in quadratura i contributi standard indipendenti.
Il limite NON è una deviazione standard e non va usato come tale senza
una convenzione esplicita. Le funzioni statistiche richiedono incertezze standard.

Fonti:
Keysight 1000 X-Series, 5992-1965, pp. 17, 18, 22:
https://www.keysight.com/us/en/assets/7018-05520/data-sheets/5992-1965.pdf
Keysight 1000 X-Series Service Guide, p. 21 (fondo scala):
https://www.manualslib.com/manual/1496355/Keysight-Technologies-Infiniivision-1000-X-Series.html?page=21
Fluke 45 Users Manual, appendice A, pp. A-1--A-7:
https://assets.fluke.com/manuals/45______umeng0400.pdf
GW Instek LCR-800 (accuratezza di base, non bilancio completo):
https://www.gwinstek.com/en-global/products/detail/LCR-800

Arduino UNO R4 Minima, ArduinoCore-renesas, cores/arduino/time.cpp (micros):
https://github.com/arduino/ArduinoCore-renesas/blob/main/cores/arduino/time.cpp
Renesas RA4M1 Group Datasheet, tabella Clock timing (HOCO 48 MHz):
https://www.renesas.com/en/document/dst/ra4m1-group-datasheet

Ispirato alle funzioni di Adriano Alagia, signal_analisys/error.py.
Le specifiche dipendono dalle condizioni di misura e calibrazione reali.
"""
import warnings
import numpy as np

__version__ = '2.1.0'
__all__ = ['incertezza_standard', 'limite_strumentale', 'stima_div_verticale',
           'stima_div_orizzontale', 'oscilloscopio_tensione', 'oscilloscopio_tempo',
           'oscilloscopio_frequenza', 'dsox1102g', 'risoluzione_fluke',
           'fluke_tensione_dc', 'fluke_tensione_ac', 'fluke_resistenza', 'fluke45',
           'lcr819', 'incertezza_media',
           'lsb_adc', 'incertezza_quantizzazione', 'incertezza_combinata',
           'propaga_incertezza', 'propaga_limite', 'chi_quadro',
           'chi_quadro_ridotto', 'arduino_r4_tempo', 'arduino_r4_frequenza']


def _numero(x, nome, minimo=None):
    x = float(x)
    if not np.isfinite(x) or (minimo is not None and x < minimo):
        raise ValueError(f'{nome}: valore non valido')
    return x


def _array(x, nome):
    a = np.asarray(x, dtype=float)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f'{nome}: dati vuoti o non finiti')
    return a


def _campione(x, minimo=1):
    a = _array(x, 'dati')
    if a.ndim != 1 or len(a) < minimo:
        raise ValueError(f'Servono almeno {minimo} dati in un array 1D')
    return a


def incertezza_standard(delta):
    """Semintervallo delta -> incertezza standard, distribuzione rettangolare."""
    delta = _array(delta, 'delta')
    if np.any(delta < 0):
        raise ValueError('Il limite deve essere non negativo')
    return delta / np.sqrt(3)


def _metodo(delta, metodo):
    if metodo == 'conservativo':
        return delta
    if metodo == 'uniforme':
        return incertezza_standard(delta)
    raise ValueError("metodo: 'conservativo' oppure 'uniforme'")


def limite_strumentale(valore, percentuale, digit=0, risoluzione=0,
                       extra=0, *, metodo='conservativo'):
    """Limite generico: percentuale/100 * |valore| + digit*risoluzione + extra.
    percentuale in percento (0.025 significa 0.025%, NON 0.00025).
    Tutti i termini additivi nella stessa unità del valore.
    """
    v = abs(_numero(valore, 'valore'))
    delta = (_numero(percentuale, 'percentuale', 0)/100*v
             + _numero(digit, 'digit', 0)*_numero(risoluzione, 'risoluzione', 0)
             + _numero(extra, 'extra', 0))
    return _metodo(delta, metodo)


# 1. OSCILLOSCOPIO KEYSIGHT DSOX1102G

def stima_div_verticale(V):
    """Stima V/div: prima scala che contiene |V| in 6 divisioni (sonda 1x)."""
    V = abs(_numero(V, 'V'))
    scale = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05,
             0.1, 0.2, 0.5, 1, 2, 5, 10]
    for div in scale:
        if V <= 6*div:
            return div
    raise ValueError('Tensione fuori dal campo della stima; indicare scala e sonda')


def stima_div_orizzontale(T):
    """Stima s/div: prima scala 1-2-5 che contiene T in 5 divisioni."""
    T = abs(_numero(T, 'T'))
    for exp in range(-9, 2):
        for b in (1, 2, 5):
            div = b * 10.0**exp
            if div >= 5e-9 and T <= 5*div:
                return div
    raise ValueError('Intervallo troppo lungo per la stima')


def oscilloscopio_tensione(V, div_verticale=None, *, metodo='conservativo',
                          attenuazione=1):
    """Differenza di tensione, due cursori sullo stesso canale.
    Scala in V/div riferita alla punta della sonda. Attenuazione=10 per sonda 10x.
    Guadagno e contributo dei due cursori riferiti al fondo scala (Keysight).
    Al confine esatto 10 mV/div si usa 3%, come nella Service Guide.
    A 500 microvolt/div (riferiti all'ingresso) il fondo scala è 8 mV.
    Non comprende l'accuratezza della sonda o l'errore di posizionamento dei cursori.
    """
    V = abs(_numero(V, 'V'))
    a = _numero(attenuazione, 'attenuazione', 0)
    if a == 0:
        raise ValueError('Attenuazione positiva richiesta')
    if div_verticale is None or div_verticale == 0:
        warnings.warn('Scala verticale stimata, non misurata', stacklevel=2)
        div_verticale = a*stima_div_verticale(V/a)
    div = _numero(div_verticale, 'V/div', 0)
    if div <= 0 or V > 8*div:
        raise ValueError('Scala non valida o differenza oltre le 8 divisioni')
    # La scala all'ingresso dello strumento esclude il fattore della sonda.
    scala_ingresso = div / a
    # Eccezione della Service Guide: 500 µV/div corrispondono a 8 mV FS.
    fondo_scala = 0.008 * a if np.isclose(scala_ingresso, 0.0005, rtol=1e-9, atol=0) else 8 * div
    # Accuratezza del guadagno verticale: 3% o 4% del fondo scala.
    gain_acc = 0.03 if scala_ingresso >= 0.01 else 0.04
    gain_err = gain_acc * fondo_scala
    # Accuratezza differenziale dei due cursori: ulteriore 0,5% FS.
    cursor_err = 0.005 * fondo_scala
    delta = gain_err + cursor_err
    return _metodo(delta, metodo)


def oscilloscopio_tempo(T, div_orizzontale=None, *, metodo='conservativo',
                       anni=0):
    """Intervallo temporale fra cursori, stesso canale. anni: stima invecchiamento
    del riferimento temporale (5 ppm/anno); default 0 usa il nominale 50 ppm.
    Non include jitter, rumore o errori di scelta dei punti.
    """
    T = abs(_numero(T, 'T'))
    if div_orizzontale is None or div_orizzontale == 0:
        warnings.warn('Scala temporale stimata, non misurata', stacklevel=2)
        div_orizzontale = stima_div_orizzontale(T)
    div = _numero(div_orizzontale, 's/div', 0)
    if not 5e-9 <= div <= 50 or T > 10*div:
        raise ValueError('Scala non valida o intervallo oltre lo schermo')
    ppm = 50 + 5*_numero(anni, 'anni', 0)
    delta = ppm*1e-6*T + 0.0016*(10*div) + 200e-12
    return _metodo(delta, metodo)


def oscilloscopio_frequenza(f, div_orizzontale=None, *, metodo='conservativo', anni=0):
    """Errore sulla frequenza da 1/T, propagazione al primo ordine: f² * errore_T.
    Non è la specifica del frequenzimetro hardware. Il limite è approssimato.
    """
    f = _numero(f, 'f', 0)
    if f == 0:
        raise ValueError('Frequenza strettamente positiva richiesta')
    T = 1/f
    delta_T = oscilloscopio_tempo(T, div_orizzontale, metodo='conservativo', anni=anni)
    if delta_T >= T:
        raise ValueError('Linearizzazione non valida: limite temporale >= periodo')
    if delta_T/T > 0.1:
        warnings.warn('Errore relativo elevato: propagazione lineare poco precisa', stacklevel=2)
    return _metodo(f**2 * delta_T, metodo)


def dsox1102g(misura, div=None, valore=None, *, metodo='conservativo', **kwargs):
    """Interfaccia simile a error.py: dp (V), dt (s), f (Hz). Specifiche Keysight per due cursori."""
    funzioni = {'dp': oscilloscopio_tensione, 'dt': oscilloscopio_tempo,
                'f': oscilloscopio_frequenza}
    if misura not in funzioni or valore is None:
        raise ValueError('Specificare misura dp/dt/f e valore')
    return funzioni[misura](valore, div, metodo=metodo, **kwargs)


# 2. MULTIMETRO FLUKE 45 — modalità MEDIUM, accuratezza DC a 1 anno
# Portata manuale esplicita preferibile. Le portate qui sono nominali.
_VDC = {0.3:1e-5, 3:1e-4, 30:1e-3, 300:1e-2, 1000:0.1}
_VAC = {0.3:1e-5, 3:1e-4, 30:1e-3, 300:1e-2, 750:0.1}
# portata: (risoluzione, percentuale, digit, contributo additivo ohm)
_R = {300:(.01,.05,2,.02), 3000:(.1,.05,2,0),
      30000:(1,.05,2,0), 300000:(10,.05,2,0), 3e6:(100,.06,2,0),
      30e6:(1000,.25,3,0), 300e6:(100000,2,0,0)}


def _portata(valore, tabella, portata):
    v = abs(_numero(valore, 'valore'))
    if portata is None:
        for p in tabella:
            if v <= p:
                return p
        raise ValueError('Valore fuori portata')
    p = _numero(portata, 'portata', 0)
    if p not in tabella or v > p:
        raise ValueError('Portata non prevista o valore fuori portata')
    return p


def risoluzione_fluke(valore, misura='vc', *, portata=None):
    """Risoluzione MEDIUM in V oppure ohm; vc, va, r. Portata stimata se omessa."""
    tabelle = {'vc':_VDC, 'va':_VAC, 'r':_R}
    if misura not in tabelle:
        raise ValueError('misura: vc, va o r')
    tab = tabelle[misura]
    p = _portata(valore, tab, portata)
    return tab[p][0] if misura == 'r' else tab[p]


def fluke_tensione_dc(V, *, portata=None, metodo='conservativo'):
    """V DC, MEDIUM; 0.025% lettura + 2 digit, calibrazione a 1 anno."""
    r = risoluzione_fluke(V, 'vc', portata=portata)
    return limite_strumentale(V, .025, 2, r, metodo=metodo)


def fluke_tensione_ac(V, f, *, portata=None, metodo='conservativo'):
    """V RMS AC, MEDIUM, 20 Hz-100 kHz. Valida entro limiti del manuale.
    Segnale almeno 1500 conteggi, crest factor <=3; verificare limiti V*Hz.
    """
    V = abs(_numero(V, 'V RMS'))
    f = _numero(f, 'f', 0)
    if not 20 <= f <= 100000:
        raise ValueError('Frequenza fuori specifica AC (20 Hz-100 kHz)')
    r = risoluzione_fluke(V, 'va', portata=portata)
    if V/r < 1500:
        warnings.warn('AC sotto 1500 conteggi: accuratezza non garantita', stacklevel=2)
    if V*f > 2e7 or V > (200 if f > 50000 else 400 if f > 20000 else 750):
        raise ValueError('Tensione/frequenza fuori dai limiti della specifica AC')
    # Ai confini si sceglie la specifica più cautelativa delle due bande.
    if f <= 50: percentuale, digit = 1, 10
    elif f < 10000: percentuale, digit = .2, 10
    elif f < 20000: percentuale, digit = .5, 10
    elif f < 50000: percentuale, digit = 2, 20
    else: percentuale, digit = 5, 50
    return limite_strumentale(V, percentuale, digit, r, metodo=metodo)


def fluke_resistenza(R, *, portata=None, metodo='conservativo'):
    """Resistenza in ohm, MEDIUM. La portata 300 Mohm è specificata al 2%."""
    R = _numero(R, 'R', 0)
    p = _portata(R, _R, portata)
    if p == 300e6 and R < 20e6:
        raise ValueError('Portata 300 Mohm non valida sotto 20 Mohm')
    r, percentuale, digit, extra = _R[p]
    return limite_strumentale(R, percentuale, digit, r, extra, metodo=metodo)


def fluke45(misura, div=0, valore=None, *, portata=None, metodo='conservativo'):
    """Interfaccia simile a error.py: r, vc, va (div = frequenza in Hz per va)."""
    if valore is None:
        raise ValueError('Specificare valore=...')
    if misura == 'r':
        return fluke_resistenza(valore, portata=portata, metodo=metodo)
    if misura == 'vc':
        return fluke_tensione_dc(valore, portata=portata, metodo=metodo)
    if misura == 'va':
        return fluke_tensione_ac(valore, div, portata=portata, metodo=metodo)
    raise ValueError('misura: r, vc oppure va')


def lcr819(valore, *, percentuale, digit=0, risoluzione=0, extra=0,
           metodo='conservativo'):
    """LCR: inserire accuratezza effettiva in %, da manuale/condizioni di prova.
    Lo 0.05% è soltanto l'accuratezza di base; non è un default universale.
    Unità del valore e della risoluzione identiche (es. F per capacità).
    """
    return limite_strumentale(valore, percentuale, digit, risoluzione, extra,
                              metodo=metodo)


# 3. STATISTICA E QUANTIZZAZIONE

def incertezza_media(dati):
    """Incertezza standard della media: s/sqrt(N), per misure indipendenti."""
    dati = _campione(dati, 2)
    return float(np.std(dati, ddof=1)/np.sqrt(len(dati)))


def lsb_adc(V_range, bit):
    """LSB = ampiezza del range analogico / 2**bit, ADC ideale."""
    V_range = _numero(V_range, 'V_range', 0)
    if V_range == 0 or not isinstance(bit, (int, np.integer)) or not 1 <= bit <= 64:
        raise ValueError('Range positivo e bit intero da 1 a 64 richiesti')
    return V_range/2**int(bit)


def incertezza_quantizzazione(LSB):
    """ADC ideale non saturo: errore uniforme tra -LSB/2 e +LSB/2."""
    LSB = _numero(LSB, 'LSB', 0)
    if LSB == 0:
        raise ValueError('LSB positivo richiesto')
    return LSB/np.sqrt(12)


def incertezza_combinata(*sigma):
    """Somma in quadratura di incertezze standard indipendenti, stessa unità.
    Per componenti correlate usare propaga_incertezza con covarianza.
    """
    s = _campione(sigma)
    if np.any(s < 0):
        raise ValueError('Incertezze non negative richieste')
    return np.linalg.norm(s)


def propaga_incertezza(derivate, sigma=None, *, covarianza=None):
    """Propagazione al primo ordine: sqrt(J C J^T).
    Fornire sigma (ingressi indipendenti) oppure l'intera matrice di covarianza.
    Le derivate sono valutate nei valori nominali delle grandezze di ingresso.
    """
    J = _campione(derivate)
    if (sigma is None) == (covarianza is None):
        raise ValueError('Specificare sigma oppure covarianza, non entrambi')
    if sigma is not None:
        s = _campione(sigma)
        if s.shape != J.shape or np.any(s < 0):
            raise ValueError('sigma deve avere dimensione di J ed essere non negativo')
        return np.linalg.norm(J*s)
    C = _array(covarianza, 'covarianza')
    if C.shape != (len(J), len(J)) or not np.allclose(C, C.T, rtol=1e-10, atol=0):
        raise ValueError('Matrice di covarianza non simmetrica o dimensione errata')
    toll = 1e-12*np.max(np.abs(C))
    if np.min(np.linalg.eigvalsh(C)) < -toll:
        raise ValueError('Matrice di covarianza non semidefinita positiva')
    return np.sqrt(max(0, float(J @ C @ J)))


def propaga_limite(derivate, delta):
    """Limite worst-case linearizzato: somma |derivata_i| * delta_i.
    Diverso dalla propagazione statistica in quadratura; non è un limite esatto
    per funzioni non lineari se i termini di ordine superiore sono significativi.
    """
    J, d = _campione(derivate), _campione(delta)
    if J.shape != d.shape or np.any(d < 0):
        raise ValueError('Dimensioni incompatibili o limiti negativi')
    return float(np.sum(np.abs(J)*d))


# 4. CHI-QUADRO

def _sigma_fit(sigma, N):
    s = _array(sigma, 'sigma')
    if s.ndim == 0:
        s = np.full(N, float(s))
    if s.shape != (N,) or np.any(s <= 0):
        raise ValueError('sigma positivo, scalare oppure N elementi')
    return s


def chi_quadro(y, y_modello, sigma):
    """Somma dei residui normalizzati al quadrato, errori y indipendenti.
    sigma deve essere standard per l'interpretazione statistica usuale.
    """
    y, ym = _campione(y), _campione(y_modello)
    if y.shape != ym.shape:
        raise ValueError('Dati e modello di dimensioni diverse')
    s = _sigma_fit(sigma, len(y))
    return float(np.sum(((y-ym)/s)**2))


def chi_quadro_ridotto(y, y_modello, sigma, n_parametri):
    """Chi-quadro / (N - numero parametri liberi stimati)."""
    y = _campione(y)
    if not isinstance(n_parametri, (int, np.integer)) or not 0 <= n_parametri < len(y):
        raise ValueError('Numero di parametri non valido')
    return chi_quadro(y, y_modello, sigma)/(len(y)-n_parametri)



# 5. ARDUINO UNO R4 MINIMA — temporizzazione con micros()

def arduino_r4_tempo(t_tot, *, percentuale_clock=1.0, risoluzione=1e-6,
                    metodo='conservativo'):
    """Incertezza sulla durata fra due letture di micros(), in secondi.

    t_tot e risoluzione in secondi. percentuale_clock in percento (1 = 1%).
    Default condizionato: HOCO a 48 MHz, VCC 1.8–5.5 V, temperatura
    da -20 a 85 °C (datasheet RA4M1, 47.52–48.48 MHz).
    Verificare sorgente clock, versione del core e condizioni reali.
    La risoluzione predefinita di 1 us e' quella del valore intero restituito
    da micros() nel core Arduino Renesas; non equivale ad accuratezza assoluta.
    Per la differenza di due letture si assume cautelativamente un limite
    complessivo di una risoluzione, modellato come uniforme.
    conservativo: somma dei limiti (modello linearizzato del clock).
    uniforme: quadratura dei contributi standard, assunti indipendenti.
    Non include jitter, latenza, errori software o variabilita' fra acquisizioni.
    Il contributo di clock e' comune ai campioni e non diminuisce come 1/sqrt(N).
    """
    t = _numero(t_tot, 't_tot', 0)
    if t == 0:
        raise ValueError('Durata strettamente positiva richiesta')
    p = _numero(percentuale_clock, 'percentuale_clock', 0)
    r = _numero(risoluzione, 'risoluzione', 0)
    if p >= 100 or r == 0:
        raise ValueError('Percentuale < 100 e risoluzione positiva richieste')
    delta_clock = (p/100)*t
    if metodo == 'conservativo':
        return r + delta_clock
    if metodo == 'uniforme':
        return float(np.hypot(r, delta_clock)/np.sqrt(3))
    raise ValueError("metodo: 'conservativo' oppure 'uniforme'")


def arduino_r4_frequenza(t_tot, n_campioni, *, percentuale_clock=1.0,
                        risoluzione=1e-6, metodo='conservativo'):
    """Incertezza su f = n_campioni/t_tot, in Hz; durata in secondi.
    n_campioni e' il numero esatto di iterazioni del ciclo temporizzato.
    Usa arduino_r4_tempo con le medesime ipotesi e propaga al primo ordine:
    u_f = (n_campioni/t_tot**2)*u_t.
    Non stima la dispersione degli intervalli fra campioni.
    """
    if (not isinstance(n_campioni, (int, np.integer))
            or isinstance(n_campioni, (bool, np.bool_)) or n_campioni <= 0):
        raise ValueError('Numero di campioni intero positivo richiesto')
    t = _numero(t_tot, 't_tot', 0)
    u_t = arduino_r4_tempo(t, percentuale_clock=percentuale_clock,
                          risoluzione=risoluzione, metodo=metodo)
    if u_t >= t:
        raise ValueError('Propagazione non valida: incertezza >= durata')
    if u_t/t > 0.1:
        warnings.warn('Incertezza relativa elevata: propagazione lineare poco precisa',
                      stacklevel=2)
    return n_campioni*u_t/t**2
