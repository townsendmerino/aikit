//go:build darwin

package gpu

import "testing"

// TestEmptyBufferConstructors pins that every constructor accepts a zero-length request and
// answers a Buffer of Len 0 that binds like any other. Metal answers nil for
// newBufferWithLength:0, the answer MustBuf reports as out of memory, so an empty input must
// never reach the allocator as a zero-byte request.
func TestEmptyBufferConstructors(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no GPU device: %v", err)
	}
	defer d.ReleaseObjects()
	defer d.ReleaseAll()
	for _, c := range []struct {
		name string
		f    func() Buffer
	}{
		{"NewBufferOf[float32](nil)", func() Buffer { return NewBufferOf[float32](d, nil) }},
		{"NewBufferOf[int8](empty)", func() Buffer { return NewBufferOf(d, []int8{}) }},
		{"NewBufferLenOf[uint32](0)", func() Buffer { return NewBufferLenOf[uint32](d, 0) }},
		{"NewBufferLen(0)", func() Buffer { return d.NewBufferLen(0) }},
		{"NewBufferBytes(0)", func() Buffer { return d.NewBufferBytes(0) }},
	} {
		t.Run(c.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("panicked: %v", r)
				}
			}()
			b := c.f()
			if b.id == 0 {
				t.Fatal("no MTLBuffer behind an empty Buffer")
			}
			if b.Len() != 0 {
				t.Errorf("Len is %d, want 0", b.Len())
			}
			if n := len(b.Floats()) + len(b.Int8s()) + len(b.U16s()) + len(b.U32s()); n != 0 {
				t.Errorf("the typed views of an empty Buffer hold %d elements in all, want 0", n)
			}
			if err := Upload(b, []float32(nil)); err != nil {
				t.Errorf("empty upload: %v", err)
			}
			if err := Download(b, []float32(nil)); err != nil {
				t.Errorf("empty download: %v", err)
			}
		})
	}
}

// TestTypedViewsStayInsideTheAllocation pins the typed views against the MTLBuffer's real
// byte length. Len is in the constructor's unit — bytes for NewBufferBytes, elements of T for
// NewBufferOf[T] — so a view of a wider element type than the buffer was built with must be
// cut to what the allocation holds, while a view in the constructor's own unit keeps Len.
func TestTypedViewsStayInsideTheAllocation(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no GPU device: %v", err)
	}
	defer d.ReleaseObjects()
	defer d.ReleaseAll()

	bytesBuf := d.NewBufferBytes(4096)
	i8 := NewBufferOf(d, make([]int8, 4096))
	u16 := NewBufferOf(d, make([]uint16, 100))
	f32 := d.NewBufferLen(100)
	for _, c := range []struct {
		name      string
		got, want int
	}{
		{"NewBufferBytes(4096).Floats", len(bytesBuf.Floats()), 1024},
		{"NewBufferBytes(4096).U32s", len(bytesBuf.U32s()), 1024},
		{"NewBufferBytes(4096).U16s", len(bytesBuf.U16s()), 2048},
		{"NewBufferBytes(4096).Int8s", len(bytesBuf.Int8s()), 4096},
		{"NewBufferOf[int8](4096).Floats", len(i8.Floats()), 1024},
		{"NewBufferOf[int8](4096).Int8s", len(i8.Int8s()), 4096},
		{"NewBufferOf[uint16](100).U32s", len(u16.U32s()), 50},
		{"NewBufferOf[uint16](100).U16s", len(u16.U16s()), 100},
		{"NewBufferLen(100).Floats", len(f32.Floats()), 100},
		{"NewBufferLen(100).U32s", len(f32.U32s()), 100},
		{"NewBufferLen(100).Int8s", len(f32.Int8s()), 100},
	} {
		if c.got != c.want {
			t.Errorf("%s has %d elements, want %d", c.name, c.got, c.want)
		}
	}
}
