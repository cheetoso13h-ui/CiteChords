# CiteChord — v0.1 · prototyp offline

Analiza progresji harmonicznej z pełnego miksu audio albo wielogłosowego MIDI.
Program sam nie generuje melodii i nie wymusza skali podczas detekcji.

## GitHub Actions
1. Rozpakuj ZIP. Zawartość folderu CiteChord (również ukryty .github) umieść
   bezpośrednio w głównym katalogu nowego repozytorium.
2. Commit/push. W Actions wybierz Build CiteChord (Windows x64).
   Można też kliknąć Run workflow.
3. Po sukcesie pobierz artefakt CiteChord-Windows-x64, rozpakuj całość
   i uruchom CiteChord.exe. Nie przenoś samego EXE z folderu _internal.
4. To aplikacja standalone, nie VST. Docelowy Windows 10/11 x64.
   Windows 7 nie jest zweryfikowany i współczesne zależności mogą go nie obsługiwać.

## Użycie
- Open audio / MIDI: WAV, FLAC, MP3 (jeśli dekoder libsndfile obsługuje
  dany plik), OGG, AIFF, MIDI format 0/1.
- Opcjonalnie dołącz pliki Harmony, Bass, Drums, wyrównane czasowo do
  oryginału. Stem folder obsługuje folder Demucs (other, piano, guitar).
- Puste BPM i start = automatyczny szacunek. Jeśli siatka nie pasuje,
  wpisz BPM i początek pierwszego beatu w sekundach. Dla EDM metrum 4
  i Resolution 2 to analiza co pół ćwierćnuty; 4 = co 1/16.
- ANALYZE. Podgląd waveform, akordów, poziomu pewności i powtórzeń.
- Export MIDI: 01_Full_Arrangement.mid (pełne akordy, rzeczywiste czasy
  w siatce projektu), 02_Bass_Only.mid (osobno; zawiera nuty już obecne
  w pełnych akordach), pliki sekcji oraz Unique_P*.mid (po jednym cyklu),
  chords.csv i analysis.json.
- Detected: szacowany układ nut i bas. Standard: uproszczony układ
  akordu. Alternatywy nazw mogą oznaczać identyczny zestaw nut (C6 i Am7/C).

## Drag & drop MIDI (v0.2)
Po analizie przeciągnij pole Full arrangement, Selected section, One cycle
albo Bass only do DAW. Najpierw kliknij sekcję w prawej tabeli dla dwóch
środkowych pól. Program zapisuje standardowy plik .mid do katalogu
tymczasowego i przesyła jego ścieżkę jako systemowe DND_Files.
Nie zweryfikowano jeszcze odbioru przeciągania w FL Studio na Windows.
W razie problemu użyj Export MIDI i przeciągnij plik z Eksploratora.

## NeuralNote / stem separation
Wczytaj MIDI wyeksportowany z zewnętrznego transkryptora, np. NeuralNote.
CiteChord analizuje harmoniczną strukturę nut: wagi czasowe, bas, akordy
i powtarzające się wzorce; ścieżki nazwane vocal/drums są pomijane.
Nie ma wbudowanego NeuralNote ani jego modelu. Pełny miks można analizować
bez separacji; separacja jest opcjonalnym etapem zwiększającym szanse
na trafną identyfikację. Wykrywanie melodii jako ozdobników jest heurystyczne.

Opcjonalne Demucs dla użytkownika z oddzielnym środowiskiem Python:
    python separate.py utwor.wav --python SCIEZKA_DO_PYTHON_Z_DEMUCS
Demucs i jego model nie są dostarczone; muszą być zainstalowane oddzielnie.
Można równie dobrze użyć dowolnego narzędzia do separacji stemów.

## Uruchomienie ze źródeł i testy
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python app.py

CLI:
    python app.py --audio track.wav --bpm 128 --offset 0 --export wynik
    python app.py --midi transcription.mid --export wynik

## Stan prototypu
Analiza widmowa wielu częstotliwości, szacowanie BPM i beat-phase, bas,
profile akordowe, deduplikacja powtarzających się motywów, estymacja
tonacji dopiero po detekcji. Rozpoznawanie sekcji P1/P2/... (nie semantyczne
etykiety intro/build/drop), cykle 1/2/4/8/16/32 taktów; brak gwarancji
przy nietypowych długościach. Zmienny BPM nie jest jeszcze mapowany.
Nie jest to neuronowy transkryptor. Gęsty miks, silne leady, kick i
niskie nuty harmonicznych mogą zmylić analizę; dopasowanie przewrotek
i pełnego voicingu nie jest gwarantowane. Testy lokalne na syntetycznym
audio i MIDI; jeszcze bez rzeczywistych miksów EDM, bez testu GUI na
Windows oraz bez faktycznego wykonania tej akcji GitHub.
