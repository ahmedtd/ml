package array

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestF16Exhaustive checks every binary16 bit pattern against a conversion
// written independently, from the format's definition.
func TestF16Exhaustive(t *testing.T) {
	for h := range 1 << 16 {
		sign := 1.0
		if h&0x8000 != 0 {
			sign = -1.0
		}
		exp := (h >> 10) & 0x1f
		mant := float64(h & 0x3ff)

		var want float64
		switch {
		case exp == 0x1f && mant == 0:
			want = math.Inf(int(sign))
		case exp == 0x1f:
			want = math.NaN()
		case exp == 0:
			want = sign * math.Ldexp(mant/1024, -14)
		default:
			want = sign * math.Ldexp(1+mant/1024, exp-15)
		}

		got := f16Table[h]
		if math.IsNaN(want) {
			if !math.IsNaN(float64(got)) {
				t.Fatalf("f16 %#04x: got %v, want NaN", h, got)
			}
			continue
		}
		if float64(got) != want || math.Signbit(float64(got)) != (sign < 0) {
			t.Fatalf("f16 %#04x: got %v, want %v", h, got, want)
		}
	}
}

func TestBF16ToF32(t *testing.T) {
	src := []uint16{0x0000, 0x8000, 0x3f80, 0xc020, 0x7f80, 0xff80, 0x0001}
	want := []float32{0, float32(math.Copysign(0, -1)), 1, -2.5, float32(math.Inf(1)), float32(math.Inf(-1)), math.Float32frombits(0x00010000)}
	got := make([]float32, len(src))
	BF16ToF32(got, src)
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Errorf("bf16 %#04x: got %v, want %v", src[i], got[i], want[i])
		}
	}
}

// TestReadReferenceFixture reads a file written by the Python safetensors
// library, with F16, BF16 and F32 tensors of special and random values, and
// compares each 16-bit tensor against torch's own conversion to float32
// (the expected_* tensors).
// TestF32ToBF16 checks that every bfloat16 value converts back to itself, and
// the rounding of values between them.
func TestF32ToBF16(t *testing.T) {
	back := make([]uint16, 1)
	for i := range 1 << 16 {
		f := math.Float32frombits(uint32(i) << 16)
		F32ToBF16(back, []float32{f})
		if f != f {
			if back[0]&0x7fff <= 0x7f80 {
				t.Fatalf("NaN %#x became %#x", i, back[0])
			}
		} else if back[0] != uint16(i) {
			t.Fatalf("%#x became %#x", i, back[0])
		}
	}
	for _, c := range []struct {
		bits uint32
		want uint16
	}{{0x3f808000, 0x3f80}, {0x3f818000, 0x3f82}, {0x3f808001, 0x3f81}, {0xbf807fff, 0xbf80}, {0x7f7fffff, 0x7f80}} {
		F32ToBF16(back, []float32{math.Float32frombits(c.bits)})
		if back[0] != c.want {
			t.Errorf("%#x became %#x, want %#x", c.bits, back[0], c.want)
		}
	}
}

func TestReadReferenceFixture(t *testing.T) {
	fh, err := os.Open("testdata/mixed_dtypes.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	defer fh.Close()

	f, err := OpenSafeTensors(fh)
	if err != nil {
		t.Fatalf("OpenSafeTensors: %v", err)
	}

	if f.Metadata["format"] != "pt" || f.Metadata["note"] != "test fixture" {
		t.Errorf("Metadata = %v", f.Metadata)
	}
	wantNames := []string{"bf16", "expected_bf16", "expected_f16", "expected_f16_2d", "f16", "f16_2d", "f32_4d"}
	if got := f.Names(); !slices.Equal(got, wantNames) {
		t.Errorf("Names() = %v, want %v", got, wantNames)
	}
	if got := f.Tensors["f16"].DType; got != "F16" {
		t.Errorf("f16 dtype = %s", got)
	}
	if got := f.Tensors["bf16"].DType; got != "BF16" {
		t.Errorf("bf16 dtype = %s", got)
	}

	for _, name := range []string{"f16", "bf16", "f16_2d"} {
		got, err := f.ReadAF32(name)
		if err != nil {
			t.Fatalf("ReadAF32(%q): %v", name, err)
		}
		want, err := f.ReadAF32("expected_" + name)
		if err != nil {
			t.Fatalf("ReadAF32(expected_%q): %v", name, err)
		}
		if !slices.Equal(got.Shape, want.Shape) {
			t.Errorf("%s: shape %v, want %v", name, got.Shape, want.Shape)
		}
		for i := range want.V {
			if math.Float32bits(got.V[i]) != math.Float32bits(want.V[i]) {
				t.Errorf("%s[%d] = %v, want %v", name, i, got.V[i], want.V[i])
			}
		}
	}

	x, err := f.ReadAF32("f32_4d")
	if err != nil {
		t.Fatalf("ReadAF32(f32_4d): %v", err)
	}
	if !slices.Equal(x.Shape, []int{2, 3, 1, 2}) || len(x.V) != 12 {
		t.Errorf("f32_4d: shape %v, len %d", x.Shape, len(x.V))
	}

	if _, err := f.ReadAF32("missing"); err == nil {
		t.Error("ReadAF32(missing) succeeded")
	}

	// ReadF16 gives the raw bits, which widen to the expected values.
	bits, err := f.ReadF16("f16_2d")
	if err != nil {
		t.Fatalf("ReadF16(f16_2d): %v", err)
	}
	want, err := f.ReadAF32("expected_f16_2d")
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(bits))
	F16ToF32(got, bits)
	if !slices.Equal(got, want.V) {
		t.Errorf("ReadF16(f16_2d) widens to %v, want %v", got, want.V)
	}
	for _, name := range []string{"bf16", "f32_4d", "missing"} {
		if _, err := f.ReadF16(name); err == nil {
			t.Errorf("ReadF16(%q) succeeded", name)
		}
	}

	// Read16 reads either format, and says which.
	for _, c := range []struct {
		name, dtype string
		widen       func([]float32, []uint16)
	}{{"f16_2d", "F16", F16ToF32}, {"bf16", "BF16", BF16ToF32}} {
		bits, dtype, err := f.Read16(c.name)
		if err != nil {
			t.Fatalf("Read16(%s): %v", c.name, err)
		}
		if dtype != c.dtype {
			t.Errorf("Read16(%s) dtype = %s, want %s", c.name, dtype, c.dtype)
		}
		want, err := f.ReadAF32("expected_" + c.name)
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float32, len(bits))
		c.widen(got, bits)
		if !slices.Equal(got, want.V) {
			t.Errorf("Read16(%s) widens to %v, want %v", c.name, got, want.V)
		}
	}
	if _, _, err := f.Read16("f32_4d"); err == nil {
		t.Error("Read16(f32_4d) succeeded")
	}
}

func TestWriteReadRoundTrip(t *testing.T) {
	in := map[string]*AF32{
		"a": {V: []float32{1, 2, 3, 4, 5, 6}, Shape: []int{2, 3}},
		"b": {V: []float32{-1.5}, Shape: []int{1}},
		"c": {V: make([]float32, 24), Shape: []int{2, 3, 2, 2}},
	}
	for i := range in["c"].V {
		in["c"].V[i] = float32(i) * 0.25
	}

	var buf bytes.Buffer
	if err := WriteSafeTensors(&buf, in); err != nil {
		t.Fatal(err)
	}
	out, err := ReadSafeTensors(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != len(in) {
		t.Fatalf("got %d tensors, want %d", len(out), len(in))
	}
	for k, want := range in {
		got := out[k]
		if got == nil || !slices.Equal(got.Shape, want.Shape) || !slices.Equal(got.V, want.V) {
			t.Errorf("%s: got %+v, want %+v", k, got, want)
		}
	}
}

// makeSafeTensors assembles a file from a raw JSON header and data section.
func makeSafeTensors(header string, data []byte) []byte {
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint64(len(header)))
	buf.WriteString(header)
	buf.Write(data)
	return buf.Bytes()
}

func TestOpenSafeTensorsErrors(t *testing.T) {
	testCases := []struct {
		name    string
		file    []byte
		wantErr string
	}{
		{
			name:    "truncated length",
			file:    []byte{1, 2, 3},
			wantErr: "header length",
		},
		{
			name:    "header too long",
			file:    binary.LittleEndian.AppendUint64(nil, 1<<40),
			wantErr: "exceeds limit",
		},
		{
			name:    "truncated header",
			file:    makeSafeTensors(`{"a":{}}`, nil)[:12],
			wantErr: "reading header",
		},
		{
			name:    "bad json",
			file:    makeSafeTensors(`{"a":`, nil),
			wantErr: "parsing header",
		},
		{
			name:    "wrong byte length",
			file:    makeSafeTensors(`{"a":{"dtype":"F16","shape":[3],"data_offsets":[0,8]}}`, make([]byte, 8)),
			wantErr: "needs 6",
		},
		{
			name:    "backwards offsets",
			file:    makeSafeTensors(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}`, make([]byte, 4)),
			wantErr: "bad data_offsets",
		},
		{
			name:    "missing offsets",
			file:    makeSafeTensors(`{"a":{"dtype":"F32","shape":[1]}}`, make([]byte, 4)),
			wantErr: "must have 2 elements",
		},
		{
			name:    "negative dim",
			file:    makeSafeTensors(`{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,0]}}`, nil),
			wantErr: "bad shape",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := OpenSafeTensors(bytes.NewReader(tc.file))
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("err = %v, want containing %q", err, tc.wantErr)
			}
		})
	}
}

func TestReadAF32Errors(t *testing.T) {
	file := makeSafeTensors(
		`{"i":{"dtype":"I64","shape":[1],"data_offsets":[0,8]},`+
			`"short":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},`+
			`"empty":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}`,
		make([]byte, 12), // "short" runs past the end of the file.
	)
	f, err := OpenSafeTensors(bytes.NewReader(file))
	if err != nil {
		t.Fatalf("OpenSafeTensors: %v", err)
	}
	for name, wantErr := range map[string]string{
		"i":     "unsupported dtype I64",
		"short": "while reading",
		"empty": "zero elements",
	} {
		if _, err := f.ReadAF32(name); err == nil || !strings.Contains(err.Error(), wantErr) {
			t.Errorf("ReadAF32(%q): err = %v, want containing %q", name, err, wantErr)
		}
	}
}

// TestRealTextEncoders opens the Flux text encoder checkpoints, if
// ML_TEXT_ENCODERS_DIR points at a directory containing them.
func TestRealTextEncoders(t *testing.T) {
	dir := os.Getenv("ML_TEXT_ENCODERS_DIR")
	if dir == "" {
		t.Skip("ML_TEXT_ENCODERS_DIR not set")
	}

	testCases := []struct {
		file       string
		numTensors int
		numParams  int
		probe      string
		probeShape []int
	}{
		{"clip_l.safetensors", 196, 123_060_480, "text_model.embeddings.position_embedding.weight", []int{77, 768}},
		{"t5xxl_fp16.safetensors", 220, 4_893_906_944, "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", []int{32, 64}},
	}
	for _, tc := range testCases {
		t.Run(tc.file, func(t *testing.T) {
			fh, err := os.Open(filepath.Join(dir, tc.file))
			if err != nil {
				t.Fatal(err)
			}
			defer fh.Close()

			f, err := OpenSafeTensors(fh)
			if err != nil {
				t.Fatalf("OpenSafeTensors: %v", err)
			}
			if len(f.Tensors) != tc.numTensors {
				t.Errorf("%d tensors, want %d", len(f.Tensors), tc.numTensors)
			}
			params := 0
			for _, info := range f.Tensors {
				params += info.NumElements()
			}
			if params != tc.numParams {
				t.Errorf("%d params, want %d", params, tc.numParams)
			}

			x, err := f.ReadAF32(tc.probe)
			if err != nil {
				t.Fatalf("ReadAF32: %v", err)
			}
			if !slices.Equal(x.Shape, tc.probeShape) {
				t.Errorf("shape %v, want %v", x.Shape, tc.probeShape)
			}
			nonzero := 0
			for _, v := range x.V {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("non-finite value %v", v)
				}
				if v != 0 {
					nonzero++
				}
			}
			if nonzero == 0 {
				t.Error("tensor is all zeros")
			}
		})
	}
}

func TestMapSafeTensors(t *testing.T) {
	m, err := MapSafeTensors("testdata/mixed_dtypes.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for _, name := range []string{"f16_2d", "bf16"} {
		view, vdtype, err := m.View16(name)
		if err != nil {
			t.Fatalf("View16(%s): %v", name, err)
		}
		bits, dtype, err := m.Read16(name)
		if err != nil {
			t.Fatal(err)
		}
		if vdtype != dtype || !slices.Equal(view, bits) {
			t.Errorf("View16(%s) = %v %v, Read16 gives %v %v", name, vdtype, view, dtype, bits)
		}
	}
	if _, _, err := m.View16("f32_4d"); err == nil {
		t.Error("View16(f32_4d) succeeded")
	}
}

// TestF8E4M3 checks a file with an F8_E4M3 tensor, and the conversion's
// landmark values, which are PyTorch's for float8_e4m3fn.
func TestF8E4M3(t *testing.T) {
	bits := []uint8{0x00, 0x01, 0x07, 0x08, 0x38, 0x7e, 0x81, 0xfe, 0x7f}
	want := []float32{0, 0x1p-9, 7 * 0x1p-9, 0x1p-6, 1, 448, -0x1p-9, -448}
	header := `{"w":{"dtype":"F8_E4M3","shape":[3,3],"data_offsets":[0,9]}}`
	data := append(binary.LittleEndian.AppendUint64(nil, uint64(len(header))), header...)
	path := filepath.Join(t.TempDir(), "fp8.safetensors")
	if err := os.WriteFile(path, append(data, bits...), 0o600); err != nil {
		t.Fatal(err)
	}
	m, err := MapSafeTensors(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if view, err := m.View8("w"); err != nil || !slices.Equal(view, bits) {
		t.Errorf("View8 = %v, %v, want %v", view, err, bits)
	}
	if _, _, err := m.View16("w"); err == nil {
		t.Error("View16 of an F8_E4M3 tensor succeeded")
	}
	a, err := m.ReadAF32("w")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a.V[:8], want) || a.V[8] == a.V[8] {
		t.Errorf("ReadAF32 = %v, want %v and NaN", a.V, want)
	}
}
