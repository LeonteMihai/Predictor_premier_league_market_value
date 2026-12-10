# Predictor de valoare de piață — Premier League

O aplicație educațională care estimează **valoarea de piață a unui jucător, în
milioane de euro**, folosind regresie liniară. Modelul învață din statisticile de
joc din sezonul **2016/17** și din cotele raportate pentru loturile din
**2017/18**. Proiectul ilustrează o problemă de învățare supervizată cu o țintă
numerică. Estimările se raportează la acea perioadă istorică.

## Pornire pe Windows

Ai nevoie de Python 3.12 sau mai nou și de internet pentru instalarea pachetelor
și descărcarea datelor. Din PowerShell, clonează proiectul sau intră direct în
folderul lui dacă ai deja o copie.

```powershell
git clone https://github.com/LeonteMihai/Predictor_premier_league_market_value.git
cd Predictor_premier_league_market_value
```

Creează mediul virtual, instalează dependențele și generează CSV-ul.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe prepare_dataset.py
```

Pornește Streamlit din același folder. Poți folosi aceeași comandă la rulările
următoare, cu mediul virtual și datasetul deja pregătite.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

Deschide [aplicația locală](http://127.0.0.1:8501/). Terminalul rămâne ocupat cât
timp rulează aplicația. Oprește serverul cu **Ctrl+C**.

## Ce arăți într-o prezentare

| Filă | Ce poți demonstra |
| --- | --- |
| **Estimează** | Alege o poziție și apasă **Estimează** cu valorile implicite. Schimbă o statistică, păstrează restul valorilor și compară rezultatele. Formularul primește totalurile unui sezon și calculează ratele intern. |
| **Jucători** | Alege un jucător din dataset și apasă **Afișează graficul**. Steaua marchează cota raportată și estimarea lui, alături de estimările pentru jucători de pe aceeași poziție. |
| **Evaluare** | Arată întâi rezultatele pe setul de test și formulele metricilor. Apoi folosește graficele interactive pentru a explica supraestimările și subestimările. |
| **Cum funcționează** | Explică printr-un exemplu de ce comparăm golurile la 90 de minute și cum ajunge regresia de la statistici la o cotă. |

Pentru demonstrația din formular, poți estima mai întâi un atacant și apoi un
portar. Diferența dintre câmpuri arată de ce proiectul tratează portarii separat.
În **Statistici suplimentare folosite de model**, câmpul **Rating mediu** reprezintă
punctele medii pe meci din Fantasy Premier League (FPL). De exemplu, 120 de
puncte în 30 de meciuri înseamnă 4 puncte FPL pe meci.

## De unde vin datele

| Sursă | Ce preluăm |
| --- | --- |
| [Fantasy Premier League 2016/17](https://github.com/vaastav/Fantasy-Premier-League/tree/7ca01d3821a68ced454cd1f2195be40ed697629b/data/2016-17) | Minute, goluri, assisturi, statistici defensive și indicatori FPL. Din fișierele celor 38 de etape se calculează aparițiile și se adună unele acțiuni defensive. O apariție se numără când jucătorul a avut minute în etapa respectivă. |
| [Datasetul de cote și loturi EPL 2017/18](https://github.com/shakir5154/Linear-Regression-to-predict-Market-Value/blob/85a594403278f7c322c81f8ef9ae1a2f20907dc8/epldata_final.csv) | Nume, club, poziție, vârstă și valoare de piață. Coloana țintă din CSV-ul final este `market_value_m_eur`. |

[`prepare_dataset.py`](prepare_dataset.py) descarcă versiuni fixe ale surselor și
unește fișierele după numele jucătorilor. Elimină diferențele de diacritice,
spațiere și punctuație și aplică o listă de aliasuri pentru nume scrise diferit.
Păstrează jucătorii asociați în ambele surse care trec validarea datelor. La
verificare, scriptul a generat **318 jucători**.

CSV-ul rezultat se salvează în `data/premier_league_players.csv`. Este generat
local și ignorat de Git. Dacă ai un CSV creat cu o versiune mai veche a
scriptului, regenerează-l pentru a include coloanele FPL și defensive.

Repository-ul FPL atribuie datele platformelor Fantasy Premier League și
Understat. Consultă condițiile surselor înainte de a redistribui fișierele.
[Licența sursei FPL](https://github.com/vaastav/Fantasy-Premier-League/blob/7ca01d3821a68ced454cd1f2195be40ed697629b/LICENSE)

## Cum estimează modelul cota

```mermaid
flowchart LR
    FPL[Statistici FPL 2016/17] --> Date[Dataset pe jucători]
    Cote[Cote raportate 2017/18] --> Date
    Date --> Antrenare[Antrenare pe aproximativ 80%]
    Date --> Reantrenare[Antrenare pe toate datele]
    Antrenare --> Test[Metrici pe setul de test]
    Reantrenare --> Aplicatie[Estimări și grafice în Streamlit]
```

[`player_value_model.py`](player_value_model.py) antrenează două regresii
liniare. Ambele folosesc vârsta, vârsta la pătrat și minutele jucate. Termenul cu
vârsta la pătrat permite modelului să învețe o relație curbată între vârstă și
cotă.

| Model | Caracteristici folosite în plus |
| --- | --- |
| **Jucători de câmp** | Poziția, ratingul mediu FPL și golurile, assisturile, punctele totale, bonusul, BPS și indicele ICT raportate la 90 de minute. Modelul acceptă și statistici defensive, pe care formularul le cere la **Fundaș**. |
| **Portari** | Paradele, meciurile fără gol primit și golurile primite pe apariție. Mai folosește golurile primite pe apariție la pătrat, ratingul mediu FPL și punctele totale, bonusul și BPS raportate la 90 de minute. |

BPS este scorul folosit de FPL la acordarea punctelor de bonus. ICT combină
indicatori de influență, creativitate și amenințare ofensivă. Pentru fundași,
formularul include meciurile fără gol primit și golurile primite pe apariție,
plus tackle-urile și totalul de clearări, blocaje și interceptări la 90 de
minute.

De exemplu, 6 goluri în 900 de minute înseamnă **0,6 goluri la 90 de minute**.
Un portar cu 60 de parade în 20 de apariții are **3 parade pe apariție**. Aceste
rate fac mai ușoară compararea jucătorilor cu timp de joc diferit.

Regresia standardizează caracteristicile numerice, codifică poziția ca variabilă
categorică pentru jucătorii de câmp și învață câte o pondere pentru fiecare
caracteristică. Modelul este antrenat pe `log(1 + cota)`, ca să reducă diferența
de scară dintre cotele obișnuite și cele foarte mari. La predicție, aplică
transformarea inversă, `exp(scor) − 1`, și limitează rezultatul la minimum zero.

## Cum se citește evaluarea

Pentru fiecare dintre cele două grupuri, codul rezervă aproximativ 20% dintre
jucători pentru test, printr-o împărțire aleatorie reproductibilă
(`random_state=42`). Modelele folosite pentru metrici sunt antrenate pe celelalte
rânduri. În rularea verificată au intrat **253 de jucători la antrenare** și
**65 la test**. Metricile de mai jos reunesc predicțiile de test ale ambelor
modele.

| Metrică | Rezultat | Interpretare |
| --- | ---: | --- |
| **MAE** | 5,18 mil. € | În medie, estimările diferă de valorile raportate cu 5,18 milioane de euro. |
| **RMSE** | 8,27 mil. € | Este rădăcina mediei erorilor la pătrat. Erorile mari cântăresc mai mult. |
| **R²** | 0,650 | Suma erorilor la pătrat este cu aproximativ 65% mai mică decât pentru un reper care atribuie tuturor media cotelor din test. |

Secțiunea **Cum se calculează MAE, RMSE și R²?** arată aceleași trei calcule pe
un exemplu simplu, cu doi jucători. Valorile din tabelul de mai sus provin din
rularea pe datele reale.

### Ce vezi în grafice

După evaluare, aplicația antrenează modelele folosite în formular pe toate
datele disponibile. Aceste modele produc și estimările din grafice. Graficele
afișează până la 25 de jucători pe poziție, selectați de-a lungul intervalului
de cote raportate. Tabelul **Predicțiile din setul de test** conține separat
predicțiile folosite la calculul metricilor.

- **Axa orizontală** arată cota raportată, iar **axa verticală** arată estimarea.
- **Diagonala întreruptă** reprezintă egalitatea dintre cele două valori. Un
  punct deasupra diagonalei indică o supraestimare, iar unul dedesubt indică o
  subestimare.
- **Linia portocalie** arată tendința punctelor din acel grafic. În fila
  **Jucători**, steaua evidențiază jucătorul selectat.

### Limitele proiectului

Datele acoperă o singură perioadă istorică, iar testarea rezervă jucători din
aceeași perioadă. Performanța pe sezoane ulterioare rămâne necunoscută.
Potrivirea după nume și disponibilitatea statisticilor limitează selecția de
jucători. Rezultatul este o estimare de **valoare de piață**. O sumă negociată
într-un transfer depinde și de factori care lipsesc din model, cum ar fi
contractul și contextul negocierii.

## Structura proiectului și teste

| Fișier | Rol |
| --- | --- |
| [`prepare_dataset.py`](prepare_dataset.py) | Descarcă, curăță și îmbină datele cu pandas și requests. |
| [`player_value_model.py`](player_value_model.py) | Construiește caracteristicile, antrenează modelele și calculează metricile cu scikit-learn. |
| [`app.py`](app.py) | Servește interfața Streamlit și graficele interactive Plotly. |
| [`requirements.txt`](requirements.txt) și [`requirements-dev.txt`](requirements-dev.txt) | Listează dependențele. Fișierul de dezvoltare include și pytest. |
| [`tests/`](tests/) | Testează prelucrarea datelor, antrenarea și graficul Matplotlib păstrat în teste. |

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Depanare

- **Lipsește CSV-ul sau lipsesc statisticile noi.** Rulează
  `.\.venv\Scripts\python.exe prepare_dataset.py` cu internet disponibil, apoi
  pornește din nou aplicația.
- **Lipsește un pachet.** Rulează
  `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`.
- **PowerShell blochează activarea mediului virtual.** Folosește comenzile de
  mai sus cu `.\.venv\Scripts\python.exe`, care pornesc direct interpretorul.
- **Portul 8501 este ocupat.** Schimbă `--server.port 8501` în
  `--server.port 8502` și deschide [aplicația pe portul 8502](http://127.0.0.1:8502/).
