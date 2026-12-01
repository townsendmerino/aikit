#!/bin/bash
# KS2 window on nobara (ks-attn arms B, C, D, E), one core. Run by nobara's own session under the EXCLUSIVE lock:
#   cd ~/mycode/goinfer && python3 scripts/timing_lock.py run --label ks-attn-KS2 -- bash ~/goinfer-bench/ks/ks-attn/run-window.sh
# Inputs: build the test binary on nobara from this branch first (see BUILD below); it lands in ~/goinfer-bench/ks/ks-attn/.
# Output: ~/goinfer-bench/ks/ks-attn/out-<stamp>/. Expected wall time: about 8 minutes.
set -u
# BUILD (shared lock, before the window; run in a worktree of this branch, e.g. ~/goinfer-bench/ks/aikit-ks-attn-qktranspose):
#   git -C ~/mycode/aikit fetch origin ks-attn-qktranspose && git -C ~/mycode/aikit worktree add ~/goinfer-bench/ks/aikit-ks-attn-qktranspose FETCH_HEAD
#   mkdir -p ~/goinfer-bench/ks/ks-attn && cd ~/goinfer-bench/ks/aikit-ks-attn-qktranspose && go test -c -o ~/goinfer-bench/ks/ks-attn/ks-attn-qkt.test ./linalg/attn/
#   ~/goinfer-bench/ks/ks-attn/ks-attn-qkt.test -test.run 'TestQkAcc64AVX16T|TestQkAcc64AVX16_matches' -test.v   # bit-identity on Zen 3 first
D=~/goinfer-bench/ks/ks-attn; OUT=$D/out-$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"; cd "$D"
B=./ks-attn-qkt.test; CORE=${CORE:-2}
{
  date; date -u; uname -r; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|MHz'
  for i in 0 1 2 3; do echo "cache index$i: level $(cat /sys/devices/system/cpu/cpu0/cache/index$i/level) type $(cat /sys/devices/system/cpu/cpu0/cache/index$i/type) size $(cat /sys/devices/system/cpu/cpu0/cache/index$i/size) ways $(cat /sys/devices/system/cpu/cpu0/cache/index$i/ways_of_associativity) sets $(cat /sys/devices/system/cpu/cpu0/cache/index$i/number_of_sets)"; done
  cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_governor /sys/devices/system/cpu/cpu$CORE/cpufreq/energy_performance_preference 2>/dev/null
  cat /proc/loadavg; grep -E 'MemAvailable|SwapFree' /proc/meminfo; sha256sum $B
  echo "perf: $(perf --version 2>&1); perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid)"
} > "$OUT/box.txt" 2>&1
echo "phase 1/3: bench B/C/D/E (count 5, interleaved by -count), $(date +%T)"
timeout 15m taskset -c $CORE $B -test.run XXX -test.bench 'BenchmarkQkAcc64Transpose|BenchmarkQkAcc64Stride$|BenchmarkQkAcc64StrideF16' \
  -test.benchtime 1s -test.count 5 -test.v 2>&1 | tee "$OUT/bench.txt"
echo "phase 2/3: perf stat, streamed k16 vs T vs TP vs tiled, $(date +%T)"
for arm in 1-k16 2-T 3-TP 4-tiled; do
  timeout 5m perf stat -x, -e cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,LLC-load-misses -o "$OUT/perf-$arm.csv" \
    taskset -c $CORE $B -test.run XXX -test.bench "BenchmarkQkAcc64Transpose/streamed/hd128/s128/$arm\$" -test.benchtime 3s 2>&1 | tee -a "$OUT/perf-bench.txt"
done
echo "phase 3/3: done $(date +%T); load $(cat /proc/loadavg)" | tee "$OUT/end.txt"
