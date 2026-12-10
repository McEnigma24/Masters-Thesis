# Analiza literatury, Sionna Research Kit i miejsca na wkład własny

Dokument roboczy pod plan pracy magisterskiej (ML w PHY i adaptacji łącza 5G/6G).  
Źródła: Cammerer et al. (arXiv:2312.02601), Wiesmayr et al. (arXiv:2409.02912), Guo et al. (arXiv:2206.14383), dokumentacja [Sionna Research Kit (SRK)](https://nvlabs.github.io/sionna/rk/index.html).

---

## 1. Co jest w paperach

### 1.1 Cammerer et al. — Neural Receiver MU-MIMO (2023)

| Aspekt | Treść |
|--------|--------|
| Scenariusz | Uplink MU-MIMO OFDM (PUSCH), 30 kHz, 14 sym./slot, \(f_c=2.14\) GHz; trening 4 PRB, ewaluacja do 217 PRB |
| Kanał | 3GPP UMi, mobilność 0–34 m/s; ewaluacja TDL-B/C w HIL |
| DMRS | symbole 2 i 11, CDM — do 2 UEs na pilotach |
| MCS | stały MCS 14 (16-QAM, LDPC ~0.54) |
| Architektura | CNN init + unrolled CGNN (MLP message passing + CNN update), ~730k wag; wejście: siatka Y, opcjonalnie LS Ĥ, N₀; wyjście: LLR |
| Trening | BCE na LLR, multi-loss po iteracjach; losowe N_T (1–4), SNR, kanał |
| Baseline | LS+LMMSE; LMMSE-CE+K-best; perfect CSI+K-best |
| Wyniki | <1 dB vs LMMSE+K-best przy niższej złożoności; niższy error floor |
| Ograniczenia / future work | *„We leave it open for future work to optimize the architecture towards **real-time inference**.”*; elastyczność modulacji — wyzwanie; brak integracji OAI |

### 1.2 Wiesmayr et al. — Standard-Compliant Real-Time NRX (2024)

| Aspekt | Treść |
|--------|--------|
| Rozszerzenie | Var-MCS (QPSK/16/64-QAM), wariant **RT** \(N_{it}=2\), ~140k wag vs Large 440k, \(N_{it}=8\) |
| Latencja | **<1 ms** na A100, TensorRT **FP16**, ~350 µs/iteracja + ~270 µs init/readout @ 132 PRB, 2 UE |
| Var-MCS | masking LLR + Var-IO (osobne StateInit/Readout per MCS); RT trenowany QPSK+16-QAM |
| Kanał / fine-tuning | UMi → Double-TDL; fine-tuning na Sionna RT (Munich), 10³–10⁵ kroków |
| Wyniki | <0.7 dB vs Large przy RT; @ TBLER 10% RT potrzebuje ~2–3 dB więcej niż \(N_{it}=8\) |
| Ograniczenia / future work | *„Exploring even lower quantization levels such as float8 or **int8** precision is a subject of future research.”*; FLOPs słabo korelują z latencją; fine-tuning na pomiarach rzeczywistych i **ocena systemowa** — future work; catastrophic forgetting po site fine-tuning |

### 1.3 Guo et al. — Overview CSI feedback (2022)

| Aspekt | Treść |
|--------|--------|
| Zakres | Taksonomia DL feedback: CsiNet, CRNet, ConvCsiNet, TransNet, GAN/VAE, unfolding, bit-level, multi-rate, joint CE+feedback |
| Benchmark | Tabela I: NMSE [dB] @ CR 1/4…1/64 na zestawie COST2100; Fig. 30 NMSE vs FLOPs |
| Temporal | CsiNet-LSTM, RecCsiNet — kompresja z historią; mało pracy o **predykcji przyszłego** \(H_{t+k}\) przy starzeniu (Sec. V-E) |
| Otwarte (Sec. V) | Brak realistycznych zbiorów; lekkie modele na UE; generalizacja; **zyski systemowe zamiast NMSE**; trudność wdrożenia explicit feedback w NR; AI/ML w Rel-18 |
| LA / MCS | Praktycznie brak powiązania kompresji CSI z ILLA/OLLA i throughput w cellular NR |

### 1.4 SALAD (literatura LA, arXiv:2510.05784)

- **Self-Adaptive Link Adaptation** — modelowy estymator efektywnego SINR z ACK/NACK (BCE + krzywe BLER), probing i sterowanie celem BLER; **bez sieci neuronowej**.
- Kod referencyjny: [NVlabs/salad](https://github.com/NVlabs/salad). W publicznym **SRK** są wtyczki OAI-LA, OLLA i Advanced OLLA (sigmoid-fit ILLA jak w SALAD), **nie** gotowy plugin SALAD.
- **Nie obejmuje**: kompresji CSI, Neural RX, predykcji CSI z NN — to nadal osobny wątek pracy.

---

## 2. Co już jest w Sionna Research Kit (SRK)

| Komponent | Stan w SRK |
|-----------|------------|
| **Neural Receiver PUSCH** | Plugin TensorRT FP16, gałąź `neural_rx` / kształty `srk`; **1 UE**, kafle **24 PRB**, MCS **≤10** (max 16-QAM); przetwarzanie **całego slotu** w `nr_ulsch_demodulation.c` |
| **Neural demapper** | Osobny plugin TRT |
| **Link adaptation** | OAI-LA, OLLA, Advanced OLLA (sigmoid-fit ILLA) — MAC plugin; SALAD do samodzielnego portu |
| **Emulator kanału** | CUDA CIR na próbkach **IQ** (file / ZMQ z Sionna RT); **tylko SISO** |
| **Tryb bez sprzętu** | `./scripts/start_system.sh **rfsim**` — x86 + RTX (dokumentacja: bez wymogu DGX Spark do tutoriali) |
| **Brak w SRK** | Kompresja CSI, predykcja CSI, NRX na CPU/INT8, ONNX Runtime jako oficjalny plugin, MU-MIMO NRX w tutorialu |
| **Ograniczenia integracji** | Pretrained ONNX z Sionna **0.18 + TF 2.15** w `ext/neural_rx`; repo pracy używa **Sionna 2.x + PyTorch**; zero-copy zakłada unified memory (DGX Spark) — na x86 **memcpy GPU↔CPU** |
| **Sprzęt docelowy SRK** | DGX Spark + USRP; **poza zakresem** pracy: OTA hard real-time |

**Wniosek:** Samo „podmień receiver na TRT jak w tutorialu” **nie jest** wystarczającą nowością magisterską.

---

## 3. Macierz luk (skrót)

| Moduł | Literatura | SRK | Sensowny wkład pracy |
|-------|------------|-----|----------------------|
| L1 NRX | CGNN, Var-MCS, A100 TRT FP16 | To samo (pretrained) | INT8/CPU, Pareto BLER–latencja na RTX 3060, trening Sionna 2.x→ONNX, Var-MCS/64-QAM poza limitem SRK, fine-tuning RT bez forgetting |
| L2 kompresja | NMSE na COST2100 | — | NMSE + **throughput/BLER** w Sionna SYS; CDL/UMi/RT; PTQ enkodera UE |
| L2 predykcja | LSTM przy kompresji; V-E aging | — | Predyktor @ gNB + kompresja; wpływ na MCS |
| L2 MCS | OLLA/ILLA, SALAD | Plugin LA | **NN predictor** vs OLLA/SALAD; wejście: skompresowana/przewidziana CSI |
| Cross-layer | CsiFBnet (BF), nie MCS | — | CSI (latent) → MCS; kalibracja LLR z NRX → LA |
| Integracja | Brak OAI w paperach NRX | Pełny stos rfsim | **non-RT** walidacja własnych ONNX; L2 **nFAPI** (wstrzyknięcie CSI); `nr-ulsim` jako unit test |

---

## 4. Ranking propozycji (nowość × wykonalność)

### Priorytet główny (rekomendowany zestaw)

1. **Trening i ewaluacja w Sionna 2.x (PHY + SYS)** z eksportem ONNX — baseline odtwarzalny, wykresy jakość/koszt/latencja (85% pracy).
2. **Kompresja + predykcja CSI** z metryką **systemową** (throughput przy predyktorze MCS), nie tylko NMSE — bezpośrednia odpowiedź na Sec. V-D Guo.
3. **Predyktor MCS (NN)** vs ILLA/OLLA w Sionna SYS; opcjonalnie porównanie z pluginem SALAD po uruchomieniu SRK rfsim.

### Priorytet integracji (15% — non-RT)

4. **`nr-ulsim`** — szybka walidacja NRX (BER/BLER vs SNR).
5. **SRK rfsim** — smoke test własnego modelu (plugin ONNX/TRT obok `_trt`); pomiar **rzeczywistej** latencji z memcpy na RTX 3060.
6. **L2 nFAPI** — wstrzyknięcie `nfapi_nr_csi_report_t`, skalowanie UE bez pełnego L1.

### Opcjonalne (wysoka wartość, większe ryzyko)

7. INT8 QAT + ONNX Runtime na CPU (L1 lub enkoder CSI).
8. Joint / cascaded compression + prediction.
9. Fine-tuning NRX na CIR z Sionna RT + emulator SRK (file-based CIR).

### Czego **nie powtarzać** jako głównej nowości

- Integracja pretrained NRX TRT FP16 jak w tutorialu SRK bez zmiany architektury / kwantyzacji / własnego treningu.
- Pomiar <1 ms wyłącznie na A100 bez odniesienia do dostępnego sprzętu (3060, CPU).
- Kolejny autoenkoder CSI oceniany **tylko** NMSE na COST2100 bez LA.

---

## 5. Środowisko badawcze — kolejność decyzji (zgodnie z prezentacją)

1. **Sionna RT + PHY + SYS** — możliwości L1 (łańcuch PUSCH, NRX) i L2 (abstrakcja PHY, ILLA/OLLA, schedulery, wiele UE).
2. **OAI L2** — nFAPI (CSI, skala), MAC LA (SRK plugin).
3. **OAI L1** — rodzaj danych: unit PHY (`nr-ulsim`), IQ w czasie (RFsim / SRK rfsim + CIR CUDA), brak IQ (nFAPI).
4. **Dopasowanie trybu do modułu** — tabela w slajdach prezentacji.
5. **SRK rfsim non-RT** na x86 (RTX 3060) — walidacja end-to-end bez USRP/DGX Spark.

---

## 6. Ryzyka (skrót)

| Ryzyko | Mitygacja |
|--------|-----------|
| SRK / 5GC w WSL (SCTP, RAM 8 GB) | Docker na hoście / PLGrid; zwiększenie `.wslconfig`; test rfsim jako milestone |
| Brak unified memory (x86) | Traktować memcpy jako wynik; non-RT akceptowalne |
| Konflikt Sionna 2.x vs TF 0.18 w SRK | Własny eksport ONNX pod kształty `srk` lub plugin ONNX Runtime |
| Brak improvement architektonicznego | Wkład = analiza Pareto + cross-layer + integracja |

---

## 7. Do weryfikacji w trakcie pracy

- Pełna lektura SALAD (2510.05784) pod kątem porównania z NN MCS.
- Czy w wybranej wersji OAI/SRK istnieją hooki pod CSI compression (brak w oficjalnych tutorialach SRK na 2026-02).
- Decyzja do stycznia: wersje Sionna 2.x, commit SRK/OAI, lista trybów (harmonogram w prezentacji).

---

## 8. Aktualizacja literatury (2024–2026) — poprzedni wariant rdzenia (rozszerzenie)

**Ustalenie historyczne (luty 2026):** wariant **link adaptation świadomego Neural Receivera** (miara z LLR/BMDR → predykcja → MCS). Obecnie **niski priorytet**, równorzędnie z HARQ/kalibracją LLR — patrz sekcja 9.

### 8.1 Wybrane prace (co robią / czego nie robią)

| Praca | Co zrobiono | Czego brak względem pracy magisterskiej |
|-------|-------------|----------------------------------------|
| Kela et al. arXiv:2610.05936 (2026) | DeepRx + DeepLA + DeepTPC w SLS, +27% UPT | Symulator komercyjny; DeepLA na SINR, nie na LLR NRX; brak stosu OAI |
| Site-specific NRX arXiv:2603.09644 | Fine-tuning OTA ETH, BLER | Stały MCS / LA klasyczne; brak nowej metryki LA |
| SoftBank 2026 (Transformer NRX + LA) | +60% uplink OTA przy włączonym LA | Brak analizy strat przez tabele BLER dla LMMSE |
| SALAD arXiv:2510.05784 | LA z ACK/NACK, +15% SE | Nie uwzględnia odbiornika neuronowego |
| BMDR arXiv:2203.06273 | LA dla detektorów nieliniowych, symulacja | Brak NRX slot-level, brak OAI |
| Nokia arXiv:2506.21796 | CSI compression OTA, throughput | Downlink feedback; nie uplink NRX+LA |
| CSI pred. arXiv:2511.20160 | GRU vs Wiener pod LA | Predykcja SINR, nie miary z LLR NRX |
| LWM-TF arXiv:2610.21013 | Foundation model na siatce TF | Inny problem (pre-training); ILLA z marginesem |

### 8.2 Nowa macierz luk

| Moduł | Status w literaturze | Wkład pracy |
|-------|---------------------|-------------|
| L1 NRX | Dojrzały (Cammerer, Wiesmayr, SRK) | Odtworzenie + eksport miary LA z LLR |
| LA świadome NRX | BMDR teoretycznie; OTA bez strat OLLA | Pomiar strat; NN-LA vs OLLA/SALAD |
| Predykcja | SINR/CQI (2510.24400, 2511.20160) | Predykcja **metryki z LLR** |
| Kompresja CSI | TR 38.843, Nokia OTA | Pobocznie: CsiNet + wpływ na MCS |
| Integracja | Kela w SLS; SRK bez MCS z LLR | OAI: `nr-ulsim`, rfsim, hook L1→MAC |

### 8.3 Pytania badawcze (prezentacja)

1. Straty zysku NRX przy klasycznym ILLA+OLLA.
2. MI/BMDR z LLR vs SINR/EESM w predykcji BLER.
3. NN-LA (+ predykcja) vs OLLA/SALAD (throughput, zbieżność).
4. Kalibracja LLR po ONNX (HARQ, LA).

### 8.4 Bibliografia rozszerzona

Pełna lista (~50 pozycji) w slajdzie **Bibliografia** w `prezentacja.tex` (grupy: NRX, LA/abstrakcja PHY, CSI, integracja i platformy).

---

## 9. Rdzeń pracy (grudzień 2026) — adaptacyjny koszt obliczeń NRX

**Ustalenie:** główna nowość to **odbiornik o adaptacyjnym koszcie obliczeń**: jeden sterownik co slot wybiera poziom \(0\ldots N\) — \(0\) = LMMSE (fallback), \(1\ldots N\) = liczba iteracji CGNN NRX (early exit), decyzja z cech pośrednich LLR (pewność, \(\Delta\)LLR, opcjonalnie \(P(\mathrm{CRC\,OK})\)). Kompresja CSI — pobocznie. **Rozszerzenia (niski priorytet, równorzędnie):** wpływ zmiennego RX na OLLA/NN-LA z miary LLR; HARQ po kalibracji (sekcja 8).

### 9.1 Literatura: przełączanie i early exit

| Praca | Co robią | Czego nie pokrywają |
|-------|----------|---------------------|
| arXiv:2509.18574 | Learnable decider NRX vs LMMSE per RG | Jedna skala \(0\ldots N\); brak slot-level 5G CGNN bez dwóch równoległych łańcuchów |
| arXiv:2605.26157 | Detect-and-rollback (równoległy DeepRx + MMSE) | Wyższy koszt obliczeń; brak OAI |
| OJCOMS 2026 Bounded NRX | Klasyczny fallback wokół LLR | Odporność, nie Pareto iteracji |
| arXiv:2505.15570 | OOD w NRX | Brak sterownika głębokości |
| Wiesmayr arXiv:2409.02912 | Multi-loss, dowolne \(N_{it}\) | Głębokość ustawiana ręcznie, nie co slot |
| IEEE JSAC 2022 DyNN | Early exit MIMO DetNet | Nie odbiornik całego slotu 5G NR |
| arXiv:2010.15376 (Chen et al., JSAC 2021) | Adaptacyjna głębokość unrolled PGD | Inny problem niż CGNN NRX slot-level |
| Helsinki MSc 2022 (iterative DeepRx) | Osobna sieć przewiduje liczbę iteracji CNN | Brak LMMSE poziom 0, brak CGNN |
| ARCHES (MobiHoc 2026) | Przełączanie AI vs MMSE estymatora kanału co slot | Nie głębokość NRX ani early exit |
| TR 38.843 Rel-19 | Fallback / monitoring AI | Brak algorytmu Pareto BLER–latencja |

### 9.2 Macierz luk (aktualna)

| Moduł | Literatura | Wkład pracy |
|-------|------------|-------------|
| Sterownik pewności | Częściowo (rollback, decider) | Poziomy \(0\ldots N\), early exit + fallback w jednym sterowniku |
| Koszt obliczeń | Wiesmayr (stałe \(N_{it}\)) | Pareto BLER vs iteracje / p99 latencji |
| OOD | 2505.15570 | Test poziomu 0 vs pełny NRX i vs rollback |
| LA / HARQ | SALAD, BMDR, sekcja 8 | Rozszerzenie: wpływ zmiennego RX na OLLA |
| Integracja | SRK stały NRX | OAI `nr-ulsim`, rfsim, TRT o zmiennej głębokości |
| Kompresja CSI | TR 38.843, Nokia | Pobocznie |

### 9.3 Pytania badawcze (prezentacja)

1. Pewność z odczytów pośrednich vs SINR/decider (AUROC, kalibracja).
2. Oszczędność iteracji / p99 przy stałym BLER (Pareto).
3. Fallback poziom 0 w OOD vs detect-and-rollback.
4. Rozszerzenia: OLLA/NN-LA; HARQ po kalibracji LLR.

### 9.4 Priorytety

| Priorytet | Zakres |
|-----------|--------|
| **Rdzeń** | NRX multi-loss + sterownik \(0\ldots N\), Sionna PHY/SYS, OAI non-RT |
| **Rozszerzenia** | NN-LA z miary LLR; HARQ/kalibracja — po etapie 1 |
| **Poboczne** | Kompresja CSI (odtworzenie) |

Bibliografia rozszerzona w `prezentacja.tex`: grupa **Przełączanie odbiorników i adaptacyjna głębokość**.