package linalg

import "testing"

// TestMatmulBT_serialPathAllocatesNothing holds what a caller running many small matmuls on its own workers needs (an
// attention tile folds a prompt's rows through MatmulBT a few thousand outputs at a time, twice per key block): below
// the fan-out threshold neither the package-level MatmulBT nor a Workspace's allocates. A Workspace that does fan out
// must allocate, which shows the count can see the fan-out's closure (break-it-first, CONTRIBUTING.md).
func TestMatmulBT_serialPathAllocatesNothing(t *testing.T) {
	const M, K, N = 32, 64, 512
	if M*K*N >= parThreshold {
		t.Fatalf("the shape is %d MACs, not below the default fan-out threshold %d", M*K*N, parThreshold)
	}
	a, b, dst := seqF32(M*K, 1), seqF32(N*K, 2), make([]float32, M*N)

	if n := testing.AllocsPerRun(20, func() { MatmulBT(a, b, dst, M, K, N) }); n != 0 {
		t.Errorf("MatmulBT below the threshold: %v allocations a call, want none", n)
	}
	serial := &Workspace{}
	serial.SetThreshold(1 << 62)
	if n := testing.AllocsPerRun(20, func() { serial.MatmulBT(a, b, dst, M, K, N) }); n != 0 {
		t.Errorf("Workspace.MatmulBT below its threshold: %v allocations a call, want none", n)
	}
	fanned := &Workspace{}
	fanned.SetThreshold(0)
	fanned.SetWorkers(2)
	if n := testing.AllocsPerRun(20, func() { fanned.MatmulBT(a, b, dst, M, K, N) }); n == 0 {
		t.Error("Workspace.MatmulBT above its threshold allocated nothing: the count cannot see a fan-out")
	}
}
