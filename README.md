# Predictor de valoare de piață — Premier League

Aplicație educațională care estimează valoarea de piață a unui jucător cu
regresie liniară. Folosește statistici reale din sezonul EPL 2016/17 pentru a
estima valorile de piață raportate pentru loturile 2017/18. Nu este o evaluare
a valorii actuale a jucătorilor.

## Date și limitări

La pregătirea datasetului, proiectul descarcă două surse istorice:

- [Statisticile FPL 2016/17](https://github.com/vaastav/Fantasy-Premier-League/tree/7ca01d3821a68ced454cd1f2195be40ed697629b/data/2016-17):
  goluri, assisturi, minute, parade, meciuri fără gol primit și goluri primite.
  Aparițiile sunt numărate din fișierele celor 38 de etape. Licența repo-ului
  precizează că datele aparțin Premier League și Understat.
- [Dataset EPL 2017/18 cu valori de piață](https://github.com/shakir5154/Linear-Regression-to-predict-Market-Value/blob/85a594403278f7c322c81f8ef9ae1a2f20907dc8/epldata_final.csv):
  vârstă, poziție, club și valoare de piață. README-ul sursei indică date
  preluate din Kaggle și Transfermarkt; mirror-ul GitHub nu declară o licență
  pentru fișierul de date.

Scriptul unește jucătorii după nume normalizate și aliasuri explicite. Jucătorii
fără statistici asociabile sunt excluși; valorile lipsă nu sunt inventate și
nu există fallback aleatoriu sau apeluri Gemini. Datasetul rezultat este
salvat local și ignorat de Git.

Sursele nu sunt un API oficial unificat, iar potrivirea numelor poate omite
jucători. Verifică termenii surselor înainte de redistribuirea datelor sau de
folosirea comercială. Modelul este o demonstrație pe o singură perioadă
istorică: evaluarea MAE/RMSE/R² folosește o împărțire aleatorie reproductibilă,
nu un test pe sezoane viitoare. Nu folosi scorul ca predicție de piață actuală.

## Structura proiectului

```text
premier_league_predictor/
├── app.py                         # Interfața Streamlit
├── player_value_model.py          # Caracteristici, antrenare și evaluare
├── prepare_dataset.py             # Descărcare și îmbinare surse
├── requirements.txt               # Dependențe runtime
├── requirements-dev.txt           # Dependențe runtime + pytest
├── data/
│   ├── .gitkeep
│   └── premier_league_players.csv # Generat local, nu este inclus în Git
└── tests/
    └── test_model.py
```

## Instalare și rulare (Windows PowerShell)

Este recomandat Python 3.12 sau mai nou. Din folderul
`ML\premier_league_predictor`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python prepare_dataset.py
python -m streamlit run app.py
```

Aplicația se deschide la adresa afișată de Streamlit, de regulă
`http://localhost:8501`. Datasetul necesită conexiune la internet doar la
prima rulare a `prepare_dataset.py`.

Dacă PowerShell blochează activarea mediului virtual, folosește direct
executabilul său:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe prepare_dataset.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Pachete

- `pandas` — încărcarea, curățarea și îmbinarea fișierelor CSV.
- `matplotlib` — graficele de evaluare și graficele individuale.
- `requests` — descărcarea dataseturilor publice.
- `scikit-learn` — regresie liniară, preprocesare și metrici.
- `streamlit` — interfața web locală.
- `pytest` — teste, instalat prin `requirements-dev.txt`.

Nu este necesară o cheie Gemini sau football-data.org. `matplotlib` și
`python-dotenv` nu sunt folosite de această versiune.

Evaluarea afișează patru grafice într-o grilă, câte unul pentru fiecare poziție.
Punctele reprezintă jucătorii din setul de test; linia colorată este regresia
liniară a predicțiilor pe poziția respectivă, iar linia gri întreruptă indică
predicția perfectă. Tabelul listează numele jucătorilor reprezentați și valorile
reale/prezise.

În secțiunea „Grafic individual”, alege un jucător și apasă butonul.
Graficul afișează cohorta de test pentru poziția sa, regresia liniară comună
poziției și estimarea jucătorului marcată cu o stea. Datasetul conține un singur
sezon per jucător, deci nu permite estimarea unei regresii istorice proprii
fiecărui jucător.

## Modelul

Ținta este `market_value_m_eur`, valoarea de piață din sursa istorică, în
milioane de euro. Taxa de transfer este o măsură diferită și nu este folosită
ca țintă sau predictor.

Jucătorii de câmp folosesc poziția (categorică), vârsta și vârsta la pătrat,
minutele, golurile și assisturile la 90 de minute. Portarii sunt antrenați
separat cu regresie liniară: vârstă, vârstă², minute, parade pe apariție,
meciuri fără gol primit pe apariție și goluri primite pe apariție. Pentru
apariții se numără meciurile în care jucătorul a avut minute jucate.
În formular, selectează poziția `Portar` pentru a introduce aceste statistici.

Ținta este transformată logaritmic pentru a reduce influența valorilor extreme;
algoritmul rămâne regresie liniară. Evaluarea afișează MAE, RMSE și R² pentru
predicțiile de test ale ambelor modele.

Pentru a antrena un model pe alt sezon, pregătește un CSV cu coloanele
`player`, `club`, `position`, `age`, `goals`, `assists`, `minutes`, `saves`,
`clean_sheets`, `goals_conceded`, `matches_played` și `market_value_m_eur`,
apoi înlocuiește fișierul local generat cu datasetul verificat pentru acel sezon.

## Teste

```powershell
python -m pytest
```
