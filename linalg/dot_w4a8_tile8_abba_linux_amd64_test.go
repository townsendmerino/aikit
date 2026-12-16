//go:build amd64 && linux

package linalg

import (
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

var (
	tile8ABBAOut     = flag.String("tile8.abba", "", "CSV path: run TestW4A8Tile8ABBA and write every pair there")
	tile8ABBAPairs   = flag.Int("tile8.pairs", 10, "timed pairs per cell for TestW4A8Tile8ABBA")
	tile8ABBAArmTime = flag.Duration("tile8.armtime", 250*time.Millisecond, "target wall time of one arm of one pair")
	tile8ABBAWorkers = flag.String("tile8.workers", "1,8,16", "comma-separated worker counts for TestW4A8Tile8ABBA")
	tile8ABBAMats    = flag.String("tile8.mats", "gate,down", "comma-separated projections in -tile8.realdir for TestW4A8Tile8ABBA")
	tile8ABBAMaxBusy = flag.Float64("tile8.maxbusy", 1.0, "a pair is void when other processes used more than this many CPUs in the quiet second before it")
)

// TestW4A8Tile8ABBA times tile8Run's three arms on each real projection in -tile8.realdir: base (the replaced
// 4-row driver), P (that driver on the new panel) and T (the production driver). Each pair runs base P T T P base, so
// both ratios are time-symmetric and a linear drift cancels; a ratio above 1 means the new arm is faster. Before
// each pair the test idles one second and records the CPU busy time of every other process in it, Tctl and the
// load average (which counts this process's own workers, so it is context, not the void test). One discarded base
// arm then runs, so the first timed arm does not start cold after the idle second. Every call is
// also timed on its own, and each arm records the median and the slowest of its calls beside its mean, so a stall
// that hits one arm can be told apart from the kernel's cost.
func TestW4A8Tile8ABBA(t *testing.T) {
	tile8Skip(t)
	if *tile8ABBAOut == "" || *tile8RealDir == "" {
		t.Skip("-tile8.abba and -tile8.realdir not set")
	}
	var workers []int
	for _, s := range strings.Split(*tile8ABBAWorkers, ",") {
		w, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil {
			t.Fatal(err)
		}
		workers = append(workers, w)
	}
	f, err := os.Create(*tile8ABBAOut)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	fmt.Fprintln(f, "mat,K,N,M,workers,pair,unix,tctl_c,load1,foreign_cpus,void,iters,base1_ns,p1_ns,t1_ns,t2_ns,p2_ns,base2_ns,ratio_p,ratio_t,base1_med,p1_med,t1_med,t2_med,p2_med,base2_med,ratio_p_med,ratio_t_med,max_over_med")
	start := time.Now()
	type cell struct {
		name string
		M, w int
	}
	var cells []cell
	for _, name := range strings.Split(*tile8ABBAMats, ",") {
		for _, M := range []int{32, 512} {
			for _, w := range workers {
				cells = append(cells, cell{name, M, w})
			}
		}
	}
	mats := map[string]tile8Mat{}
	for ci, c := range cells {
		m, ok := mats[c.name]
		if !ok {
			m = loadTile8Mat(t, c.name)
			mats[c.name] = m
		}
		aq, as := tile8Acts(rand.New(rand.NewPCG(1, uint64(c.M))), c.M, m.K, -1)
		dst := make([]float32, c.M*m.N)
		arms := [3]int{4, -4, 8}
		per := make([]time.Duration, 0, 4096)
		call := func(rows, iters int) time.Duration {
			per = per[:0]
			t0 := time.Now()
			for range iters {
				c0 := time.Now()
				tile8Run(m, aq, as, dst, c.M, c.w, rows)
				per = append(per, time.Since(c0))
			}
			return time.Since(t0)
		}
		for _, rows := range arms {
			call(rows, 3)
		}
		one := call(4, 5) / 5
		iters := max(1, int(*tile8ABBAArmTime/max(one, 1)))
		for p := range *tile8ABBAPairs {
			foreign, err := tile8ForeignCPUs(time.Second)
			if err != nil {
				t.Fatalf("reading CPU busy time: %v", err)
			}
			tctl, err := tile8Tctl()
			if err != nil {
				t.Fatalf("reading Tctl: %v", err)
			}
			load, err := tile8Load1()
			if err != nil {
				t.Fatalf("reading the load average: %v", err)
			}
			void := foreign > *tile8ABBAMaxBusy
			call(arms[0], iters)
			order := [6]int{0, 1, 2, 2, 1, 0}
			var ns, med [6]float64
			worst := 0.0
			for k, a := range order {
				ns[k] = float64(call(arms[a], iters).Nanoseconds()) / float64(iters)
				slices.Sort(per)
				med[k] = float64(per[len(per)/2].Nanoseconds())
				worst = max(worst, float64(per[len(per)-1].Nanoseconds())/med[k])
			}
			rp := (ns[0] + ns[5]) / (ns[1] + ns[4])
			rt := (ns[0] + ns[5]) / (ns[2] + ns[3])
			rpm := (med[0] + med[5]) / (med[1] + med[4])
			rtm := (med[0] + med[5]) / (med[2] + med[3])
			fmt.Fprintf(f, "%s,%d,%d,%d,%d,%d,%d,%.1f,%.2f,%.3f,%t,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.4f,%.4f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.4f,%.4f,%.2f\n",
				c.name, m.K, m.N, c.M, c.w, p+1, time.Now().Unix(), tctl, load, foreign, void, iters,
				ns[0], ns[1], ns[2], ns[3], ns[4], ns[5], rp, rt, med[0], med[1], med[2], med[3], med[4], med[5], rpm, rtm, worst)
			fmt.Fprintf(os.Stderr, "tile8abba cell %d/%d %s M%d w%d pair %d/%d P %.4f T %.4f (median %.4f %.4f) tctl %.1f foreign %.2f void %t elapsed %s\n",
				ci+1, len(cells), c.name, c.M, c.w, p+1, *tile8ABBAPairs, rp, rt, rpm, rtm, tctl, foreign, void, time.Since(start).Round(time.Second))
		}
		if err := f.Sync(); err != nil {
			t.Fatalf("writing %s: %v", *tile8ABBAOut, err)
		}
	}
}

// TestW4A8Tile8Memory reports, per projection in -tile8.realdir and per arm, the activation panel the driver
// sweeps (rows and bytes) and the heap allocations of one driver call over all N columns at one worker.
func TestW4A8Tile8Memory(t *testing.T) {
	tile8Skip(t)
	if *tile8RealDir == "" {
		t.Skip("-tile8.realdir not set")
	}
	for _, name := range []string{"gate", "down"} {
		m := loadTile8Mat(t, name)
		mb4 := max(4, (w4a8TilePanelBytes/m.K)&^3)
		mb8 := w4a8PanelRows(w4a8TilePanelBytes, m.K)
		for _, M := range []int{32, 512} {
			aq, as := tile8Acts(rand.New(rand.NewPCG(1, uint64(M))), M, m.K, -1)
			dst := make([]float32, M*m.N)
			for _, rows := range []int{4, -4, 8} {
				mb := mb4
				if rows != 4 {
					mb = mb8
				}
				mb = min(mb, M&^3)
				tile8Run(m, aq, as, dst, M, 1, rows)
				allocs := testing.AllocsPerRun(20, func() { tile8Run(m, aq, as, dst, M, 1, rows) })
				var before, after runtime.MemStats
				runtime.ReadMemStats(&before)
				for range 20 {
					tile8Run(m, aq, as, dst, M, 1, rows)
				}
				runtime.ReadMemStats(&after)
				t.Logf("%s K%d N%d M%d arm %d: panel %d rows = %d B, w16 scratch %d B, allocs/call %.1f, bytes/call %.1f",
					name, m.K, m.N, M, rows, mb, mb*m.K, 2*(m.K/32)*32, allocs, float64(after.TotalAlloc-before.TotalAlloc)/20)
			}
		}
	}
}

// tile8ForeignCPUs sleeps for d and returns the CPUs' worth of busy time every process but this one used in it.
func tile8ForeignCPUs(d time.Duration) (float64, error) {
	b0, err := tile8SysBusy()
	if err != nil {
		return 0, err
	}
	s0, err := tile8SelfTicks()
	if err != nil {
		return 0, err
	}
	t0 := time.Now()
	time.Sleep(d)
	b1, err := tile8SysBusy()
	if err != nil {
		return 0, err
	}
	s1, err := tile8SelfTicks()
	if err != nil {
		return 0, err
	}
	return (float64(b1-b0) - float64(s1-s0)) / 100 / time.Since(t0).Seconds(), nil
}

// tile8SysBusy is /proc/stat's aggregate non-idle jiffies (user, nice, system, irq, softirq, steal).
func tile8SysBusy() (int64, error) {
	b, err := os.ReadFile("/proc/stat")
	if err != nil {
		return 0, err
	}
	line, _, _ := strings.Cut(string(b), "\n")
	fs := strings.Fields(line)
	if len(fs) < 9 || fs[0] != "cpu" {
		return 0, fmt.Errorf("/proc/stat: unexpected first line %q", line)
	}
	var busy int64
	for _, i := range []int{1, 2, 3, 6, 7, 8} {
		v, err := strconv.ParseInt(fs[i], 10, 64)
		if err != nil {
			return 0, fmt.Errorf("/proc/stat field %d: %w", i, err)
		}
		busy += v
	}
	return busy, nil
}

// tile8SelfTicks is this process's utime+stime in jiffies.
func tile8SelfTicks() (int64, error) {
	b, err := os.ReadFile("/proc/self/stat")
	if err != nil {
		return 0, err
	}
	s := string(b)
	fs := strings.Fields(s[strings.LastIndexByte(s, ')')+2:])
	if len(fs) < 13 {
		return 0, fmt.Errorf("/proc/self/stat: %d fields after the command name", len(fs))
	}
	u, err := strconv.ParseInt(fs[11], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("/proc/self/stat utime: %w", err)
	}
	st, err := strconv.ParseInt(fs[12], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("/proc/self/stat stime: %w", err)
	}
	return u + st, nil
}

// tile8Tctl reads the k10temp Tctl sensor in degrees C. It returns -1 when the host has no k10temp sensor, and an
// error when the sensor exists but cannot be read.
func tile8Tctl() (float64, error) {
	for i := range 16 {
		dir := fmt.Sprintf("/sys/class/hwmon/hwmon%d/", i)
		name, err := os.ReadFile(dir + "name")
		if err != nil || strings.TrimSpace(string(name)) != "k10temp" {
			continue // no such hwmon device, or not the CPU sensor
		}
		v, err := os.ReadFile(dir + "temp1_input")
		if err != nil {
			return 0, err
		}
		mc, err := strconv.Atoi(strings.TrimSpace(string(v)))
		if err != nil {
			return 0, fmt.Errorf("%stemp1_input: %w", dir, err)
		}
		return float64(mc) / 1000, nil
	}
	return -1, nil
}

func tile8Load1() (float64, error) {
	b, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return 0, err
	}
	fs := strings.Fields(string(b))
	if len(fs) == 0 {
		return 0, fmt.Errorf("/proc/loadavg is empty")
	}
	return strconv.ParseFloat(fs[0], 64)
}
