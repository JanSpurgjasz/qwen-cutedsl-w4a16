# Podręcznik inżynierski: Pisanie, optymalizacja i integracja kerneli W4A16 dla LLM (CuTe DSL / Triton / vLLM)

Dokument stanowi techniczną specyfikację, check-listę oraz zbiór zweryfikowanych zasad inżynierskich dla inferencji skwantyzowanych modeli LLM (`W4A16`, asymetryczne `group_size=128`) na GPU NVIDIA (architektura Ada Lovelace / Ampere; punkt odniesienia: RTX 4070 Ti Super, 66 SM, 48 MB L2, 672 GB/s GDDR6X). Przeznaczony jako ściągawka inżynierska oraz kontekst/dokumentacja dla modeli LLM generujących kod kerneli.

---

## 1. Model Roofline i budżet sprzętowy

Zanim zoptymalizujesz pierwszą linię kodu, policz fizyczny limit problemu.

* **Reżim pracy (`M` = liczba tokenów przetwarzanych w jednym kroku):**
  * **Memory-bound (`M = 1..16`, dekodowanie i weryfikacja spekulacji):** czas zależy niemal wyłącznie od liczby bajtów przesłanych z VRAM (GDDR6X / HBM). Oszczędzanie FLOP-ów nie przyspiesza kernela, jeśli nie zmniejsza ruchu pamięci lub ciśnienia na rejestry.
  * **Strefa przejściowa (`M = 16..64`):** równowaga między przepustowością VRAM a przepustowością Tensor Cores i kosztem dekwantyzacji w rejestrach.
  * **Compute-bound (`M > 64`, prefill):** wygrywa surowa wydajność FP16/BF16 Tensor Cores (cuBLAS).
* **Dokładny koszt wag w W4A16 (`group_size = 128`):**
  * `0.5 B (INT4) + (2 B scale + 2 B zero) / 128 = 0.53125 B / wagę` (+6% narzutu metadanych względem gołego INT4).
  * Dla modelu ~1.5B (113 warstw liniowych z `lm_head`) wszystkie wagi zajmują ~820 MB.
* **Realny sufit sprzętowy (GDDR6X na SM 8.9):**
  * Teoretyczne `100%` (672 GB/s) jest nieosiągalne przez narzuty kontrolera DRAM i odświeżanie.
  * Realny szczyt dobrze napisanego kernela `M = 1` to **88–92% pasma teoretycznego** (ok. `590–621 GB/s` na karcie `672 GB/s`).
  * Całkowity czas kroku `M = 1` = czas warstw liniowych + narzut nieliniowy (FlashAttention, KV cache, RMSNorm, RoPE, sampling ≈ `0.30–0.45 ms`).

---

## 2. Architektura kerneli i wzorce optymalizacyjne

### 2.1. Matematyczna faktoryzacja dekwantyzacji
Nigdy nie dekwantyzuj każdej wagi z osobna przed mnożeniem (`q * s + z` dla każdego elementu w pętli wewnętrznej). Dla grupy 128 wag używaj tożsamości:

    sum_{k=0..127} x[m, k] * (s[n] * q[n, k] + z[n])
      = s[n] * sum_{k=0..127} (x[m, k] * q[n, k]) + z[n] * sum_{k=0..127} x[m, k]

* Tensor Cores (`tl.dot`) albo akumulatory FMA liczą iloczyn z czystymi `q in [0..15]`.
* Skalowanie przez `s` i dodanie `z * sum(x)` odbywa się **raz na całą grupę 128 wag** (128x mniej operacji skalujących).

### 2.2. Układ pamięci (Memory Layout) i koalescowanie
* **Wagi `w_q`:** układ **`W_row [N, K // 2]`** (`uint8`, dolny nibble = parzyste `k`, górny = nieparzyste `k`) zapewnia koalescowane ładowania wektorowe wzdłuż `K` dla `M = 1` (`LDG.64`) i dobrze znosi szerokie macierze (`gate_up`, `lm_head`) w `tc_gemm`.
  * *Przestroga:* alternatywny układ kolumnowy `W_col [K // 2, N]` usuwa `tl.trans` i `tl.split` w Tritonie, ale przy szerokim `N` (np. `17920`) tworzy rozrzucone skoki po pamięci i potrafi zbić przepustowość o >50% na warstwach MLP. Nie duplikuj wag na kartach 16 GB.
* **Skale i zero-pointy (`scales`, `zeros`):**
  * Dla **CuTe DSL (`M = 1..3`)** trzymaj układ **`[N, K // 128]`** (każdy warp czyta jeden ciągły wiersz `n`).
  * Dla **Triton TC GEMM (`M = 4..64`)** prekomputuj przy ładowaniu modelu przetransponowane bufory **`scales_t` i `zeros_t` o kształcie `[K // 128, N]`**. W przeciwnym razie odczyt `S[offs_n, g]` przy stałym `g` skacze co `2 * (K // 128)` bajtów i marnuje ponad 90% transferu sektorów L2 (48–64 sektory zamiast 4).
* **Wyrównanie (Alignment):** deklaruj `assumed_align=16` dla `x` i `w_q` w CuTe DSL, aby kompilator generował instrukcje wektorowe (`LDG.64` / `LDG.128`) zamiast serii odczytów bajtowych.

### 2.3. Eliminacja wąskiego gardła konwersji `I2F` (Bit-trick BF16)
Na Ada Lovelace potok konwersji `Int -> Float` (`I2F`) ma `8x` mniejszą przepustowość niż potok FMA (`16` vs `128 ops/clk/SM`). W kernelach Triton TC GEMM unikaj `(p & 0x0F).to(tl.bfloat16)`. Zamiast tego buduj liczbę BF16 operacjami bitowymi z biasem `16.0` (`0x4180`):

    # W IEEE-754 bfloat16: 0x4180 == 16.0 (wykładnik 2^4, 7-bitowa mantysa o kroku 1/8).
    # Przesunięcie q in [0..15] o 3 bity (8*q) daje BITOWO DOKŁADNE bf16(16.0 + q).
    BIAS_U16 = tl.full((), 0x4180, tl.uint16)
    lo = (((p & 0x0F).to(tl.uint16) << 3) | BIAS_U16).to(tl.bfloat16, bitcast=True)
    hi = (((p & 0xF0).to(tl.uint16) >> 1) | BIAS_U16).to(tl.bfloat16, bitcast=True)

    # Korekta przesunięcia 16.0 raz na grupę 128 wag:
    z_adj = z - 16.0 * s
    acc += g_dot * s[None, :] + x_sum[:, None] * z_adj[None, :]

* *Dlaczego `0x4180` (16.0), a NIE `0x4300` (128.0):* stała `0x4300` nie wymaga przesunięcia `<< 3`, ale dodaje i odejmuje `128 * s * sum(x)`, co przy 7-bitowej mantysie BF16 wprowadza błąd kasowania psujący dobór tokenów (spadek acceptance rate w spekulacji `Suffix`). `0x4180` redukuje kasowanie 8-krotnie przy zachowaniu pełnej szybkości.

### 2.4. Rejestry, `SPLIT_K`, wielkość gridu i L2 swizzling
* **Limit rejestrów (Register Spilling):**
  * W skalarnych kernelach Small-M (`cutedsl_w4a16_small_m`) każdy dodatkowy wiersz `M` dodaje akumulator i bufor `x` w rejestrach — powyżej **`M = 3`** presja na rejestry przełamuje zysk z jednokrotnego odczytu wag.
  * W Triton TC GEMM na układzie `W_row` (z `tl.split` + `tl.trans`) zwiększenie `BLOCK_M` z `16` na `32` przy `num_stages = 3` powoduje register spilling i spadek wydajności o 25–40%. Bezpiecznym optimum na SM 8.9 jest **`BLOCK_M = 16, num_warps = 4, num_stages = 3`**.
* **Nasycanie SM-ów przez `SPLIT_K` (ze sfuzowanym epilogiem):**
  * Gdy `N` jest małe (np. `N = 1536`, `BLOCK_N = 32` -> tylko 48 bloków na 66 SM-ów), GPU stoi częściowo bezczynne, zwłaszcza przy długim `K` (`down_proj`, `K = 8960`).
  * Rozwiązanie: podziel redukcję po `K` (`SPLIT_K = 2` dla `K < 4096`, `SPLIT_K = 4` dla `K >= 4096`), zapisując sumy częściowe do bufora `fp32 [SPLIT_K, M, N]`.
  * **Kluczowe:** redukcję `SPLIT_K` + dodanie `bias` + rzutowanie do `bf16` wykonuj **jednym sfuzowanym kernelem Tritona** (`_splitk_reduce_epilogue_kernel`), nigdy łańcuchem `partials.sum(0) + bias; .to(bf16)` (który odpala 3 osobne kernele i dławi małe warstwy).
* **Balans liczby bloków w `M = 1`:**
  * Zbyt drobny podział (`1row-2w`, 2 wiersze/blok) wygrywa w mikro-benchmarku na pojedynczej macierzy (`621.5 GB/s`), ale na `lm_head` (`N = 151936`) uruchamia ~76 tys. bloków, co w pełnym grafie vLLM wprowadza narzut szeregowania.
  * Konfiguracja **`2row-4w`** (4 warpy/blok, 2 wiersze/warp = 8 wierszy/blok, ~19 tys. bloków na `lm_head`) wygrywa w end-to-end i ponownie używa wektora `x` między dwoma wierszami wag.
* **Kolejność osi gridu dla cache'u L2:**
  * W TC GEMM ustaw `grid = (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), SPLIT_K)` (`pid_m` na osi 0, `pid_n` na osi 1). Przy `M > 16` kolejne kafelki po `M` uruchamiają się równolegle dla tego samego kafelka wag i współdzielą go w 48 MB L2 zamiast wczytywać wagi dwukrotnie z GDDR6X.

### 2.5. Zero-Copy i niepsucie pipeliningu (`cp.async`)
* **Nie paduj wejścia `x` na zewnątrz kernela:** robienie `torch.zeros((16, K))` + `copy_` dla `M < 16` dokłada 2 kernele na każdą warstwę (226 zbędnych kerneli/krok na modelu 28-warstwowym -> strata 15–20% w vLLM).
* **Nie klamruj indeksów w `tl.load` przez `tl.minimum(offs_m, M - 1)`:** nieliniowy indeks uniemożliwia kompilatorowi Tritona dowiedzenie ciągłości adresu i wyłącza sprzętowy pipelining `cp.async` (`-20%` wydajności nawet dla `M = 16`).
* **Wzorzec zwycięski:** liniowe `offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)` z prostą maską `mask=mask_m[:, None], other=0.0` w `tl.load` i `mask=mask_m[:, None] & mask_n[None, :]` w `tl.store`.

---

## 3. Matryca decyzyjna: kiedy czego używać

### 3.1. Routing po liczbie tokenów `M`
* **`M == 0` -> Pusty tensor `torch.empty((0, N))`:** ochrona przed pustymi chunkami w vLLM / `torch.compile`.
* **`M == 1` -> CuTe DSL GEMV (`2row-4w`, `LDG.64`, `shuffle_sync_bfly`):** najniższy narzut uruchomienia, ~90–92% pasma GDDR6X, bije Tritona i `awq_marlin` (+30–35%).
* **`M == 2..3` -> CuTe DSL `small_m` (skalarne akumulatory w rejestrach, 1 odczyt `W`):** szybszy od TC GEMM, bo nie marnuje kafelka `BLOCK_M=16` i nie płaci za `tl.split`/`tl.trans`.
* **`M == 4..64` -> Triton TC GEMM (`tl.dot`, `BLOCK_M=16`, `0x4180`, `[G,N]`, zero-copy):** płaski czas kroku dla `M=4..16`, wysoki throughput do `Batch=64` (do 3.5x szybciej od Marlina na `B=64`).
* **`M > 64` -> Triton Dequant (1 przebieg) + `F.linear` (cuBLAS):** prefill jest compute-bound — cuBLAS na pełnych Tensor Cores wygrywa z każdym fuzowanym kernelem.

### 3.2. CuTe DSL vs Triton
* **Wybierz CuTe DSL**, gdy problem jest skrajnie memory-bound (`M = 1..3`), wymaga jawnego mapowania `warp_id`/`lane_id`, redukcji w warpie (`shuffle_sync`) i minimalnego narzutu uruchomienia (`--enable-tvm-ffi`). Ryzyko: ręczne pilnowanie wyrównania i kształtów (`make_fake_compact_tensor`).
* **Wybierz Triton**, gdy piszesz kafelkowy GEMM na Tensor Cores (`tl.dot`), fuzowane epilogi (redukcja `SPLIT_K`, bias) lub dekwantyzację i chcesz automatyczny software pipelining (`num_stages`) oraz szybkie strojenie `BLOCK_N`/`SPLIT_K`. Ryzyko: wrażliwość na nieciągłe indeksowanie (wyłącza `cp.async`) i spill rejestrów przy zbyt dużych kafelkach.

### 3.3. Dekodowanie spekulatywne (`Suffix` vs `EAGLE-3`)
* **`Suffix` (n-gram lookup):**
  * *Zastosowanie:* edycja kodu, refaktoryzacja, powtarzalne struktury, odpowiedzi szablonowe.
  * *Koszt:* zerowy koszt GPU i 0 B dodatkowego VRAM.
  * *Strojenie:* dobierz `k` pod koszt weryfikacji `M = k + 1`; z szybkim zero-copy TC GEMM optymalne jest `k = 7` (`M = 8`).
* **`EAGLE-3` (lekki model draftu):**
  * *Zastosowanie:* otwarty czat, kreatywny tekst bez powtórzeń z promptu.
  * *Koszt:* wczytanie głowy draftu i `k` sekwencyjnych kroków GPU przed każdą weryfikacją.
  * *Strojenie:* przy małym targecie (1.5B–3B) **obowiązkowo kwantyzuj głowę draftu** (`"quantization": "cutedsl_w4a16"`) i używaj krótkiego `k = 2..3`. Na 7B/8B+ relatywny koszt draftu spada i opłaca się `k = 3..5`.

### 3.4. Standalone Runner vs vLLM V1
* **Standalone (`StaticCache` + CUDA Graphs):** najlepszy do badania absolutnego minimum latencji `Batch = 1` i izolowanego debugowania kerneli.
* **vLLM V1 (jako plugin):** wybór produkcyjny — przy dobrze zoptymalizowanym pluginie niemal dogania standalone na `Batch = 1` (`438` vs `450 tok/s`), a dodatkowo daje continuous batching (`~8000 tok/s` przy `B = 64`), PagedAttention, OpenAI API i wbudowane spekulatory.

---

## 4. Integracja z PyTorch, `torch.compile`, CUDA Graphs i vLLM V1

* **Kontrakt dla `torch.compile` (Dynamo/Inductor):**
  * Każdy własny dispatcher / kernel musi być zarejestrowany przez `@torch.library.custom_op("ns::op_name", mutates_args=())` oraz posiadać `@op.register_fake`, zwracający `torch.empty` o dokładnym kształcie, `device` i `dtype` wyniku (bez dotykania danych).
  * Bez tego `torch.compile` w vLLM V1 wprowadzi graph breaks albo rzuci wyjątkiem przy symbolicznym `M`.
* **Eliminacja JIT spike'ów podczas inferencji:**
  * vLLM V1 monitoruje kompilacje w locie (`jit_monitor.py`). W `process_weights_after_loading()` wywołaj raz funkcję pre-kompilującą wszystkie ścieżki CuTe DSL (`gemv(True/False)`, `small_m(2..3, True/False)`).
  * W kernelu Triton utrzymuj **stały `BLOCK_M = 16`** dla całego zakresu `M = 4..64`, aby uniknąć niespodziewanej rekompilacji nowego wariantu przy pierwszym dużym batchu (np. `Batch = 32`).
* **Zasady CUDA Graphs (szczególnie w standalone runnerach):**
  * Bufory wejściowe, pozycyjne i wyjściowe muszą mieć stałe adresy w VRAM.
  * Przy wielokrotnym `generate()` na `StaticCache` **nigdy nie twórz nowego obiektu cache** (unieważni wskaźniki w nagranych grafach) — resetuj `cumulative_length` in-place (`_reset_cache()`).
  * Indeksy pozycji (`arange_gpu`) trzymaj na GPU, unikając alokacji na CPU i kopiowań H2D w pętli dekodowania.
  * Minimalizuj synchronizacje `.item()` / `.tolist()` na WSL2 (każda wymusza pełny stall CPU<->GPU).
* **Zasady wtyczki kwantyzacji vLLM (`QuantizationConfig` + `LinearMethodBase`):**
  * Sprawdzaj podzielność `K % 128 == 0` dla każdej warstwy — jeśli nie jest spełniona, zwracaj `UnquantizedLinearMethod()`.
  * Pakuj wagi i twórz bufory `w_q`, `scales`, `zeros`, `scales_t`, `zeros_t` jednorazowo w `process_weights_after_loading()`, natychmiast usuwając oryginalny parametr `weight` (oszczędność VRAM przed alokacją KV cache).
  * Aby skwantyzować również głowę draftu w EAGLE-3, przekaż `"quantization": "cutedsl_w4a16"` wewnątrz `speculative_config`.

---

## 5. Zależności od architektury i rozmiaru modelu

* **Dobór kafelków TC GEMM względem proporcji macierzy `(N, K)`:**
  * `N <= 4096, K < 4096` (`qkv_proj`, `o_proj`): `BLOCK_N = 32, SPLIT_K = 2`.
  * `N <= 4096, K >= 4096` (`down_proj`): `BLOCK_N = 32, SPLIT_K = 4`.
  * `4096 < N <= 32768` (`gate_up_proj`): `BLOCK_N = 32, SPLIT_K = 1`.
  * `N > 32768` (`lm_head`): `BLOCK_N = 64, SPLIT_K = 1`.
  * Zawsze zabezpieczaj `SPLIT_K = min(SPLIT_K, K // 128)`.
* **Warstwy specjalne:**
  * **`embed_tokens`:** nigdy nie kwantyzuj (to lookup wiersza w tabeli, nie GEMM; kwantyzacja nic nie przyspiesza, a niszczy jakość).
  * **`lm_head`:** w małych modelach (1.5B–3B) z dużym słownikiem (151 936 tokenów w Qwen) `lm_head` stanowi ~15% wag modelu — jej kwantyzacja daje dużą przewagę na `Batch = 1` względem `awq_marlin` (który zostawia ją w FP16). Zawsze udostępnij przełącznik (`VLLM_CUTEDSL_QUANTIZE_LM_HEAD=0`) do jej wyłączenia na modelach wrażliwych jakościowo.
* **Skalowanie na większe modele (7B / 8B / 14B na 16 GB VRAM):**
  * Wagi 7B/8B w W4A16 zajmują ~4.5–5.0 GB zamiast 1.3 GB — nie dubluj wag w pamięci, pilnuj budżetu `--gpu-memory-utilization` i `--max-model-len`.
  * Na modelach 7B+ `EAGLE-3` daje znacznie wyższy mnożnik przyspieszenia niż na 1.7B, bo pojedyncza weryfikacja targetu jest 4–5x cięższa przy podobnym koszcie głowy draftu.
* **Specyfika rodzin modeli (np. Qwen2.5 vs Qwen3):**
  * Sprawdzaj dodatkowe operatory normalizacji (`qk_norm` w Qwen3), różne `hidden_size` (2048 vs 1536), domyślne tryby rozumowania (`enable_thinking`), domyślny `generation_config.json` (w vLLM nadpisuje `temperature` i `repetition_penalty`, jeśli nie użyjesz `--generation-config vllm`) oraz dtype wag w checkpointach draftu (czasem `float16` ładowany do `bfloat16`).

---

## 6. Dbanie o jakość i poprawność numeryczną

* **Asymetryczna kwantyzacja grupowa (`group_size = 128`):** zawsze preferuj `scale * q + zero` (z `min`/`max` w grupie 128 wag) nad kwantyzacją symetryczną lub per-channel — znacznie lepiej znosi outliery wag w LLM przy narzucie zaledwie +6% pamięci.
* **Zasada akumulacji FP32:** wszystkie sumy po `K`, redukcje `SPLIT_K`, korekty `z_adj` i dodawanie `bias` wykonuj w `float32`. Rzutowanie do `bfloat16` rób wyłącznie przy końcowym zapisie wyniku warstwy.
* **Weryfikacja numeryczna ze świadomością ULP w BF16:**
  * `bfloat16` ma tylko 7 bitów mantysy. Dla wyniku z przedziału `[4, 8)` (typowe przy `K = 8960`) pojedynczy krok reprezentacji (1 ULP) to dokładnie `2^(2-7) = 0.03125`.
  * Poprawne kryterium testu względem referencyjnego `F.linear(x, dequantize(w_q, scales, zeros), bias)` to `torch.allclose(out, ref, atol=4e-2, rtol=2e-2)` sprawdzane dla wszystkich kluczowych kształtów (`qkv`, `o`, `gate_up`, `down`, `lm_head`) i wszystkich gałęzi routingu (`M = 1, 2, 3, 4, 8, 16, 32, 64, 128`).
* **RTN (kwantyzacja w locie) vs kalibracja (AWQ / GPTQ):**
  * RTN działa od ręki dla dowolnego checkpointu BF16 z Hugging Face z dobrą jakością tekstu, ale przy spekulacji opartej na modelu draftu trenowanym na BF16 (`EAGLE-3`) lekko obniża zgodność rozkładu logitów (niższy acceptance rate niż na skalibrowanym AWQ).
* **Niełączność zmiennoprzecinkowa między gałęziami `M`:**
  * Ponieważ `gemv`, `small_m` i `tc_gemm` sumują iloczyny w innej kolejności, przy `temperature = 0.0` na bardzo bliskim remisie dwóch logitów ścieżka `M > 1` może wybrać inny token niż `M = 1`. To naturalne zachowanie arytmetyki GPU — porównując prędkość, mierz na stałej liczbie tokenów (`ignore_eos=True`) albo weryfikuj długość wygenerowanych odpowiedzi.

---

## 7. Metodologia benchmarkingu (jak unikać zakłamanych pomiarów)

1. **Zamykaj mikro-benchmarki w `torch.cuda.CUDAGraph`:** na WSL2 (WDDM) pętla *eager* dolicza stałe `~0.10 ms` narzutu uruchomienia na każdy kernel, całkowicie zakłamując czasy małych warstw (`qkv`, `o_proj`).
2. **Testuj Cold-L2, nie Warm-L2:** uruchamianie jednej macierzy `1536x8960` (~7 MB) w pętli mierzy prędkość 48 MB cache L2 (dając fałszywe >100% GDDR6X). Do rzetelnego pomiaru przepustowości VRAM alokuj **pełny zestaw odrębnych warstw modelu** (np. 113 macierzy ≈ 820 MB >> 48 MB L2) lub mierz `lm_head` (>100 MB).
3. **Rozgrzewaj każdy rozmiar batcha osobno przed pomiarem:** inaczej jednorazowy JIT (Triton / CuTe DSL) wpadnie w środek stopera i zafałszuje wynik o 200–500 ms.
4. **Zawsze sprawdzaj wygenerowany tekst:** błędy cache (np. brak resetu `StaticCache`) lub kwantyzacji potrafią wpędzić model w pętlę powtórzeń, która przy spekulacji sztucznie zawyża `tok/s` do nierealnych wartości.
5. **Weryfikuj logi `jit_monitor` w vLLM:** docelowy bieg produkcyjny nie powinien emitować ostrzeżeń `JIT compilation during inference`.

---

## 8. Skrótowa lista antywzorców (sekcja „DO NOT” dla LLM generującego kernele)

* **NIE** uruchamiaj `torch.zeros` + `copy_` dla paddingu `M` przed kernelem (zabija małe batche przez setki dodatkowych uruchomień kerneli na krok).
* **NIE** używaj nieliniowych indeksów (`tl.minimum(offs_m, M - 1)`) wewnątrz pętli `tl.load` w Tritonie (wyłącza wektoryzację i `cp.async`).
* **NIE** używaj stałej `0x4300` (`128 + q`) do bit-tricka w BF16 — używaj wyłącznie `0x4180` (`16 + q`), aby uniknąć utraty precyzji przy kasowaniu.
* **NIE** czytaj `scales`/`zeros` w układzie `[N, G]` w kafelkowym TC GEMM (niekoalescowane odczyty marnują przepustowość L2/DRAM) — używaj `[G, N]`.
* **NIE** redukuj wyjść `SPLIT_K` osobnymi operacjami PyTorcha (`.sum(0) + bias`) — zawsze pisz jeden sfuzowany kernel redukcji z epilogiem bias + cast.
* **NIE** przełączaj `BLOCK_M` na `32` w układzie `W_row` z `tl.split` bez sprawdzenia register spillingu i czasu w pełnym Cold-L2.
* **NIE** używaj `small_m` dla `M >= 4` — od `M = 4` zawsze kieruj obliczenia do Tensor Core GEMM.
* **NIE** ufaj wynikom *eager* na WSL2 ani testom pojedynczej małej macierzy (Warm-L2) — każdą optymalizację weryfikuj w `CUDAGraph` na Cold-L2, a ostateczną decyzję podejmuj na pełnym end-to-end w vLLM.
* **NIE** zostawiaj własnego kernela poza `torch.library.custom_op` + `register_fake`, jeśli ma działać z `torch.compile` i pełnymi CUDA Graphami w vLLM V1.
