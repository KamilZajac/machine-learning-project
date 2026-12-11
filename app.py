# 1. Biblioteki: obsługa plików, czasu, bazy SQLite, modelu i interfejsu.
from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3

import joblib
import pandas as pd
import streamlit as st


# 2. Ustalenie lokalizacji modelu, bazy i limitu długości wiadomości.
# Ścieżki liczymy od pliku aplikacji, a nie od katalogu uruchomienia.
KATALOG = Path(__file__).resolve().parent
PLIK_MODELU = KATALOG / "models" / "model.joblib"
PLIK_BAZY = KATALOG / "historia.db"
MAKS_DLUGOSC = 2000

# 3. Nagłówek i krótka instrukcja widoczna w przeglądarce.
st.set_page_config(page_title="Klasyfikator spamu", page_icon="📨")
st.title("Klasyfikator spamu")
st.write("Wpisz krótką wiadomość po angielsku. Model oceni, czy jest spamem.")
st.caption("Model uczył się na wiadomościach SMS. Wynik może być błędny.")

# 4. Kontrola pliku i wczytanie modelu przygotowanego w notebooku.
if not PLIK_MODELU.exists():
    st.error("Brak modelu. Najpierw uruchom wszystkie komórki analiza_i_model.ipynb.")
    st.stop()

# Wczytujemy własny zapisany pipeline: TF-IDF razem z klasyfikatorem.
model = joblib.load(PLIK_MODELU)

# 5. Przygotowanie tabeli na historię predykcji.
# Baza powstaje przy pierwszym uruchomieniu. Istniejąca historia zostaje zachowana.
# closing zamyka połączenie, a drugi with zatwierdza zapis lub go wycofuje.
with closing(sqlite3.connect(PLIK_BAZY)) as polaczenie, polaczenie:
    polaczenie.execute("""
        CREATE TABLE IF NOT EXISTS predykcje (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            czas TEXT NOT NULL,
            tekst TEXT NOT NULL,
            wynik TEXT NOT NULL CHECK (wynik IN ('spam', 'nie-spam'))
        )
    """)

# 6. Formularz wysyła tekst dopiero po kliknięciu przycisku.
with st.form("formularz"):
    tekst = st.text_area("Treść wiadomości (po angielsku)", height=160,
                         help=f"Wpisz maksymalnie {MAKS_DLUGOSC} znaków.")
    wyslano = st.form_submit_button("Sprawdź wiadomość")

# 7. Sprawdzenie danych wejściowych przed wywołaniem modelu.
if wyslano:
    # Usuwamy zbędne odstępy na początku i końcu tekstu.
    tekst = tekst.strip()

    # Nie zapisujemy pustych tekstów ani danych, które nie przypominają wiadomości.
    if not tekst:
        st.warning("Wpisz wiadomość przed rozpoczęciem klasyfikacji.")
    elif len(tekst) > MAKS_DLUGOSC:
        st.warning(f"Wiadomość może mieć najwyżej {MAKS_DLUGOSC} znaków.")
    elif not any(znak.isalpha() for znak in tekst):
        st.warning("Wiadomość powinna zawierać litery, a nie tylko liczby lub znaki.")
    else:
        # 8. Klasyfikacja: 0 oznacza nie-spam, a 1 spam.
        # Model przyjmuje listę tekstów. W tym przypadku lista ma jeden element.
        predykcja = int(model.predict([tekst])[0])
        wynik = "spam" if predykcja == 1 else "nie-spam"
        # Zapisujemy lokalny czas wraz z informacją o strefie czasowej.
        czas = datetime.now().astimezone().isoformat(timespec="seconds")

        # 9. Zapis tekstu, wyniku i czasu jako jednego rekordu w SQLite.
        # Parametry SQL (?) bezpiecznie obsługują m.in. apostrofy w wiadomościach.
        with closing(sqlite3.connect(PLIK_BAZY)) as polaczenie, polaczenie:
            polaczenie.execute(
                "INSERT INTO predykcje (czas, tekst, wynik) VALUES (?, ?, ?)",
                (czas, tekst, wynik),
            )

        # 10. Wyświetlenie wyniku klasyfikacji użytkownikowi.
        if wynik == "spam":
            st.error("Wynik: SPAM")
        else:
            st.success("Wynik: NIE-SPAM")

# 11. Odczyt historii od najnowszego wpisu i wyświetlenie tabeli.
# Ten fragment działa również po odświeżeniu strony; nie tworzy nowych wpisów.
st.subheader("Historia ostatnich 10 predykcji")
with closing(sqlite3.connect(PLIK_BAZY)) as polaczenie:
    historia = pd.read_sql_query(
        "SELECT wynik AS Wynik, tekst AS Tekst, czas AS Czas "
        "FROM predykcje ORDER BY id DESC LIMIT 10",
        polaczenie,
    )

if historia.empty:
    st.info("Historia jest pusta. Sprawdź pierwszą wiadomość.")
else:
    st.dataframe(historia, hide_index=True)

st.caption("Wpisany tekst jest zapisywany lokalnie w historii. Używaj przykładów bez danych osobowych.")
