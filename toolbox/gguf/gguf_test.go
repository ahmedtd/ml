package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// writer writes a GGUF file for tests.
type writer struct {
	kv      bytes.Buffer
	nKV     int
	infos   bytes.Buffer
	nTensor int
	data    []byte
}

func (w *writer) str(b *bytes.Buffer, s string) {
	binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}

func (w *writer) key(k string, typ uint32, v any) {
	w.nKV++
	w.str(&w.kv, k)
	binary.Write(&w.kv, binary.LittleEndian, typ)
	switch v := v.(type) {
	case string:
		w.str(&w.kv, v)
	case []string:
		binary.Write(&w.kv, binary.LittleEndian, uint32(kvString))
		binary.Write(&w.kv, binary.LittleEndian, uint64(len(v)))
		for _, s := range v {
			w.str(&w.kv, s)
		}
	default:
		binary.Write(&w.kv, binary.LittleEndian, v)
	}
}

func (w *writer) tensor(name string, t Type, dims []int, data []byte) {
	w.nTensor++
	for len(w.data)%32 != 0 {
		w.data = append(w.data, 0)
	}
	w.str(&w.infos, name)
	binary.Write(&w.infos, binary.LittleEndian, uint32(len(dims)))
	for _, d := range dims {
		binary.Write(&w.infos, binary.LittleEndian, uint64(d))
	}
	binary.Write(&w.infos, binary.LittleEndian, uint32(t))
	binary.Write(&w.infos, binary.LittleEndian, uint64(len(w.data)))
	w.data = append(w.data, data...)
}

func (w *writer) write(t *testing.T) string {
	var b bytes.Buffer
	b.WriteString("GGUF")
	binary.Write(&b, binary.LittleEndian, uint32(3))
	binary.Write(&b, binary.LittleEndian, uint64(w.nTensor))
	binary.Write(&b, binary.LittleEndian, uint64(w.nKV))
	b.Write(w.kv.Bytes())
	b.Write(w.infos.Bytes())
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(w.data)
	path := filepath.Join(t.TempDir(), "test.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

const (
	half1  = 0x3c00 // 1.0 as an IEEE half
	halfP5 = 0x3800 // 0.5
)

// q4K encodes a Q4_K block from its scales and mins (6 bits each, for
// eight sub-blocks of 32) and its 256 4-bit values, following llama.cpp's
// layout, and returns it with the values it stands for, for d = 1 and
// dmin = 0.5.
func q4K(sc, m [8]uint8, q []uint8) ([]byte, []float32) {
	b := make([]byte, 144)
	binary.LittleEndian.PutUint16(b, half1)
	binary.LittleEndian.PutUint16(b[2:], halfP5)
	s := b[4:16]
	for j := range 8 {
		if j < 4 {
			s[j] |= sc[j] & 63
			s[j+4] |= m[j] & 63
		} else {
			s[j+4] |= sc[j]&0xf | (m[j]&0xf)<<4
			s[j-4] |= (sc[j] >> 4) << 6
			s[j] |= (m[j] >> 4) << 6
		}
	}
	want := make([]float32, 256)
	for n := range 256 {
		j := n / 32          // the sub-block
		l := 32*(j/2) + n%32 // its byte
		if j%2 == 0 {
			b[16+l] |= q[n]
		} else {
			b[16+l] |= q[n] << 4
		}
		want[n] = float32(sc[j])*float32(q[n]) - 0.5*float32(m[j])
	}
	return b, want
}

// q5K is q4K for a Q5_K block, whose values are 5 bits.
func q5K(sc, m [8]uint8, q []uint8) ([]byte, []float32) {
	low := make([]uint8, 256)
	for n := range q {
		low[n] = q[n] & 0xf
	}
	q4, want := q4K(sc, m, low)
	high := make([]byte, 32)
	for n := range q {
		high[n%32] |= (q[n] >> 4) << (n / 32)
		want[n] = float32(sc[n/32])*float32(q[n]) - 0.5*float32(m[n/32])
	}
	return slices.Concat(q4[:16], high, q4[16:]), want
}

// q6K encodes a Q6_K block from 16 scales and 256 6-bit values, for d = 0.5.
func q6K(sc [16]int8, q []uint8) ([]byte, []float32) {
	b := make([]byte, 210)
	binary.LittleEndian.PutUint16(b[208:], halfP5)
	for i, s := range sc {
		b[192+i] = byte(s)
	}
	want := make([]float32, 256)
	for n := range 256 {
		h, r := n/128, n%128
		quarter, l := r/32, r%32
		lo := &b[64*h+l+32*(quarter&1)]
		if quarter < 2 {
			*lo |= q[n] & 0xf
		} else {
			*lo |= (q[n] & 0xf) << 4
		}
		b[128+32*h+l] |= (q[n] >> 4) << (2 * quarter)
		want[n] = 0.5 * float32(sc[8*h+l/16+2*quarter]) * float32(int(q[n])-32)
	}
	return b, want
}

func TestRead(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	w := &writer{}
	w.key("general.architecture", kvString, "test")
	w.key("test.count", kvU32, uint32(48))
	w.key("test.eps", kvF32, float32(1e-6))
	w.key("test.flag", kvBool, true)
	w.key("tokenizer.tokens", kvArray, []string{"a", "b c"})

	f32 := []float32{1, -2.5, 3, 1e-3, 0, 7, 8, 9}
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, f32)
	w.tensor("f32", F32, []int{4, 2}, buf.Bytes())

	w.tensor("f16", F16, []int{3}, []byte{0x00, 0x3c, 0x00, 0xb8, 0x01, 0x00})
	wantF16 := []float32{1, -0.5, float32(math.Ldexp(1, -24))}

	q8 := make([]byte, 34)
	binary.LittleEndian.PutUint16(q8, halfP5)
	var wantQ8 []float32
	for i := range 32 {
		v := int8(i*7 - 100)
		q8[2+i] = byte(v)
		wantQ8 = append(wantQ8, 0.5*float32(v))
	}
	w.tensor("q8", Q8_0, []int{32}, q8)

	// Two rows of two blocks each.
	var q4, q5, q6 []byte
	var wantQ4, wantQ5, wantQ6 []float32
	for range 4 {
		var sc, m [8]uint8
		for j := range 8 {
			sc[j], m[j] = uint8(rng.IntN(64)), uint8(rng.IntN(64))
		}
		q := make([]uint8, 256)
		for i := range q {
			q[i] = uint8(rng.IntN(16))
		}
		b, want := q4K(sc, m, q)
		q4, wantQ4 = append(q4, b...), append(wantQ4, want...)

		for i := range q {
			q[i] = uint8(rng.IntN(32))
		}
		b, want = q5K(sc, m, q)
		q5, wantQ5 = append(q5, b...), append(wantQ5, want...)

		var sc6 [16]int8
		for j := range sc6 {
			sc6[j] = int8(rng.IntN(256) - 128)
		}
		for i := range q {
			q[i] = uint8(rng.IntN(64))
		}
		b, want = q6K(sc6, q)
		q6, wantQ6 = append(q6, b...), append(wantQ6, want...)
	}
	w.tensor("q4", Q4_K, []int{512, 2}, q4)
	w.tensor("q5", Q5_K, []int{512, 2}, q5)
	w.tensor("q6", Q6_K, []int{512, 2}, q6)

	f, err := Open(w.write(t))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	if s, _ := f.String("general.architecture"); s != "test" {
		t.Errorf("architecture %q", s)
	}
	if n, _ := f.Int("test.count"); n != 48 {
		t.Errorf("count %d", n)
	}
	if x, _ := f.Float("test.eps"); x != float64(float32(1e-6)) {
		t.Errorf("eps %v", x)
	}
	if b, _ := f.KV["test.flag"].(bool); !b {
		t.Errorf("flag %v", f.KV["test.flag"])
	}
	if s, _ := f.KV["tokenizer.tokens"].([]string); !slices.Equal(s, []string{"a", "b c"}) {
		t.Errorf("tokens %q", s)
	}
	if s := f.Tensors["f32"].Shape(); !slices.Equal(s, []int{2, 4}) {
		t.Errorf("shape %v", s)
	}

	for _, c := range []struct {
		name string
		want []float32
	}{{"f32", f32}, {"f16", wantF16}, {"q8", wantQ8}, {"q4", wantQ4}, {"q5", wantQ5}, {"q6", wantQ6}} {
		got, _, err := f.ReadF32(c.name)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, c.want) {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
	row := make([]float32, 512)
	if err := f.Rows("q4", 1, 1, row); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(row, wantQ4[512:]) {
		t.Errorf("q4 row 1: got %v", row)
	}
	if err := f.Rows("q4", 2, 1, row); err == nil {
		t.Errorf("q4 row 2: no error")
	}
}

func TestRowsBF16(t *testing.T) {
	w := &writer{}
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, []float32{1, 1.00390625, 1.01171875, -3})
	w.tensor("f32", F32, []int{2, 2}, buf.Bytes())
	f, err := Open(w.write(t))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	got := make([]uint16, 2)
	if err := f.RowsBF16("f32", 1, 1, got); err != nil {
		t.Fatal(err)
	}
	// 1 + 3/256 rounds to 1 + 2/128; -3 is exact.
	if want := []uint16{0x3f82, 0xc040}; !slices.Equal(got, want) {
		t.Errorf("got %#x, want %#x", got, want)
	}
}
