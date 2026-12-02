# Roofline census: Apple M1 Pro, 2026-12-01

Written by `go run -C tools ./roofline` at aikit `1945a06`, Darwin/arm64, 2026-12-01T17:10:13Z. 3 passes at `-benchtime 300ms`, median ns/op; wall time 1m20s. Single-threaded. Read it against [`roofline-registration.md`](roofline-registration.md).

## Roofs (one core)

| roof | value | how |
|---|--:|---|
| f32 FMA peak | 101.1 GFLOP/s (50.5 GMAC/s f32, 25.3 f64; implies 3.16 GHz) | measured: `measureFMAPeak` |
| int8 dot peak | 204.8 GMAC/s | measured: the SDOT issue probe (sdotIssuePeak) |
| streaming read | 59.3 GB/s (32 KiB: 64.8; cross-check FAILED) | measured: `bytes.IndexByte` over 512 MiB, best of 5 |

## Rows, lowest fraction first

Bytes are each row's operands counted once, not its traffic. A resident row is held to its class's compute roof; a streamed row to the lower of that and its MACs per byte times the streaming roof.

| kernel | class | regime | shape | MiB | ns/op | GB/s | GMAC/s | binding | fraction | |
|---|---|---|---|--:|--:|--:|--:|---|--:|---|
| WeightMat.q6k_M1 | int8 | resident | M1_K512_N256 | 0.10 | 174469 | 0.628 | 0.751 | compute | 0% |  |
| WeightMat.q5k_M1 | int8 | resident | M1_K512_N320 | 0.11 | 110342 | 1.04 | 1.48 | compute | 1% |  |
| WeightMat.q4k_M1 | int8 | resident | M1_K512_N448 | 0.12 | 91072 | 1.44 | 2.52 | compute | 1% |  |
| MatmulQKAcc64Group_G4 | f64 | resident | G4_hd128_depth256 | 0.13 | 225384 | 0.609 | 0.582 | compute | 2% |  |
| MatmulAVAcc64Group_G4 | f64 | resident | G4_hd128_depth256 | 0.13 | 96253 | 1.43 | 1.36 | compute | 5% |  |
| MatmulBTW4A8F16Into_M1 | int8 | resident | M1_K512_N448_g32 | 0.12 | 11278 | 11.6 | 20.3 | compute | 10% |  |
| MatmulBTW8A8Into_M1 | int8 | resident | M1_K512_N256 | 0.13 | 5211 | 25.7 | 25.2 | compute | 12% |  |
| MatmulBTQ8Into_M1 | f32 | resident | M1_K512_N256 | 0.13 | 17096 | 7.85 | 7.67 | compute | 15% |  |
| AttendTileFused | f32 | resident | np136_hd80 | 0.12 | 305433 | 0.427 | 9.69 | compute | 19% | laggard |
| WeightMat.int4_M1 | int8 | resident | M1_K512_N448_g32_row4 | 0.12 | 4266 | 30.7 | 53.8 | compute | 26% |  |
| AttendTileFusedContractExp | f32 | resident | np136_hd80 | 0.12 | 217881 | 0.599 | 13.6 | compute | 27% | parked |
| WeightMat.int4_M32 | int8 | resident | M32_K512_N448_g32_row4 | 0.19 | 114396 | 1.7 | 64.2 | compute | 31% |  |
| MatmulQKAcc64F16 | f64 | resident | G1_hd128_depth512 | 0.13 | 8207 | 16.0 | 7.99 | compute | 32% |  |
| MatmulBT_M1 | f32 | resident | M1_K512_N64 | 0.13 | 1919 | 69.4 | 17.1 | compute | 34% |  |
| MatmulQKAcc64 | f64 | resident | G1_hd128_depth256 | 0.13 | 3422 | 38.5 | 9.58 | compute | 38% |  |
| MatmulAVAcc64F16 | f64 | resident | G1_hd128_depth512 | 0.13 | 6804 | 19.3 | 9.63 | compute | 38% |  |
| MatmulAVAcc64 | f64 | resident | G1_hd128_depth256 | 0.13 | 2993 | 44.0 | 10.9 | compute | 43% |  |
| MatmulBTW8A8Into_M32 | int8 | resident | M32_K512_N256 | 0.19 | 41561 | 4.76 | 100.9 | compute | 49% |  |
| MatmulBT_M32 | f32 | resident | M32_K512_N64 | 0.19 | 29146 | 6.75 | 36.0 | compute | 71% |  |
| MatmulBT_M1 | f32 | streamed | M1_K4096_N8192 | 128.02 | 7013560 | 19.1 | 4.78 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulBT_M32 | f32 | streamed | M32_K4096_N8192 | 128.50 | 32520050 | 4.14 | 33.0 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulBTQ8Into_M1 | f32 | streamed | M1_K4096_N32768 | 128.14 | 19410539 | 6.92 | 6.91 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulBTW8A8Into_M1 | int8 | streamed | M1_K4096_N32768 | 128.14 | 3210537 | 41.9 | 41.8 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulBTW8A8Into_M32 | int8 | streamed | M32_K4096_N32768 | 128.62 | 28035962 | 4.81 | 153.2 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulBTW4A8F16Into_M1 | int8 | streamed | M1_K4096_N58240_g32 | 127.98 | 10864053 | 12.4 | 22.0 | n/a: the streaming probe failed its cross-check | — |  |
| WeightMat.int4_M1 | int8 | streamed | M1_K4096_N58240_g32_row4 | 127.98 | 4020325 | 33.4 | 59.3 | n/a: the streaming probe failed its cross-check | — |  |
| WeightMat.int4_M32 | int8 | streamed | M32_K4096_N58240_g32_row4 | 128.47 | 108533111 | 1.24 | 70.3 | n/a: the streaming probe failed its cross-check | — |  |
| WeightMat.q4k_M1 | int8 | streamed | M1_K4096_N58240 | 127.98 | 89046573 | 1.51 | 2.68 | n/a: the streaming probe failed its cross-check | — |  |
| WeightMat.q5k_M1 | int8 | streamed | M1_K4096_N47616 | 127.89 | 125928569 | 1.06 | 1.55 | n/a: the streaming probe failed its cross-check | — |  |
| WeightMat.q6k_M1 | int8 | streamed | M1_K4096_N39936 | 127.98 | 215204250 | 0.624 | 0.76 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulQKAcc64 | f64 | streamed | G1_hd128_depth262144 | 128.00 | 6729332 | 19.9 | 4.99 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulAVAcc64 | f64 | streamed | G1_hd128_depth262144 | 128.00 | 12611503 | 10.6 | 2.66 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulQKAcc64F16 | f64 | streamed | G1_hd128_depth524288 | 128.00 | 8519772 | 15.8 | 7.88 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulAVAcc64F16 | f64 | streamed | G1_hd128_depth524288 | 128.00 | 27342823 | 4.91 | 2.45 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulQKAcc64Group_G4 | f64 | streamed | G4_hd128_depth262144 | 132.00 | 230764375 | 0.6 | 0.582 | n/a: the streaming probe failed its cross-check | — |  |
| MatmulAVAcc64Group_G4 | f64 | streamed | G4_hd128_depth262144 | 132.00 | 97976584 | 1.41 | 1.37 | n/a: the streaming probe failed its cross-check | — |  |
| SoftmaxRowContractInto | stream | resident | n32768 | 0.12 | 58490 | 2.24 | — | n/a: no cache roof measured | — |  |
| SoftmaxRowContractInto | stream | streamed | n33554432 | 128.00 | 60071299 | 2.23 | — | n/a: the streaming probe failed its cross-check | — |  |
| SiLUContractInto | stream | resident | n32768 | 0.12 | 23629 | 5.55 | — | n/a: no cache roof measured | — |  |
| SiLUContractInto | stream | streamed | n33554432 | 128.00 | 24175312 | 5.55 | — | n/a: the streaming probe failed its cross-check | — |  |
| GELUContractInto | stream | resident | n32768 | 0.12 | 88534 | 1.48 | — | n/a: no cache roof measured | — |  |
| GELUContractInto | stream | streamed | n33554432 | 128.00 | 90695125 | 1.48 | — | n/a: the streaming probe failed its cross-check | — |  |
| QuantizeRowInt8 | stream | resident | n32768 | 0.12 | 4976 | 26.3 | — | n/a: no cache roof measured | — |  |
| QuantizeRowInt8 | stream | streamed | n33554432 | 128.00 | 6129153 | 21.9 | — | n/a: the streaming probe failed its cross-check | — |  |
| F16ToF32Slice | stream | resident | n65536 | 0.12 | 3025 | 43.3 | — | n/a: no cache roof measured | — |  |
| F16ToF32Slice | stream | streamed | n67108864 | 128.00 | 6728361 | 19.9 | — | n/a: the streaming probe failed its cross-check | — |  |
| F32ToF16Slice | stream | resident | n32768 | 0.12 | 76451 | 1.71 | — | n/a: no cache roof measured | — |  |
| F32ToF16Slice | stream | streamed | n33554432 | 128.00 | 78329854 | 1.71 | — | n/a: the streaming probe failed its cross-check | — |  |
| DequantizeRowsInt8Into | stream | resident | n131072 | 0.12 | 9669 | 13.6 | — | n/a: no cache roof measured | — |  |
| DequantizeRowsInt8Into | stream | streamed | n134217728 | 128.00 | 21518372 | 6.24 | — | n/a: the streaming probe failed its cross-check | — |  |
| HammingRows | stream | resident | n131072 | 0.12 | 2347 | 55.8 | — | n/a: no cache roof measured | — |  |
| HammingRows | stream | streamed | n134217728 | 128.00 | 2553928 | 52.6 | — | n/a: the streaming probe failed its cross-check | — |  |

## Reading note (2026-12-01)

Run under the registration's exclusive lock, by day, on AC power. The registration's start gate (1-minute load under 0.3 for two
minutes) cannot be met on this machine by day with its owner's apps open; the run started instead when all CPUs were at most 10%
busy over 3 s (9.6%). The verdict is INCONCLUSIVE because the streaming probe failed its cross-check: one M1 Pro core streams DRAM
close to its own instruction rate for `bytes.IndexByte`, so the resident and streamed readings cannot differ by 2x on this core. By
the registration nothing is queued from this reading; the probe is fixed and the machine booked again. A multi-threaded NEON
read ladder on the same machine and day read 49.3 GB/s on one core and 108.9 GB/s at its best (7 threads).
