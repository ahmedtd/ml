package torchfile

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

func open(t *testing.T, path string) (*File, error) {
	t.Helper()
	fh, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { fh.Close() })
	st, err := fh.Stat()
	if err != nil {
		t.Fatal(err)
	}
	return Open(fh, st.Size())
}

// ramp returns generate.py's ramp's values at the given positions.
func ramp(at ...int) []float32 {
	out := make([]float32, len(at))
	for i, a := range at {
		out[i] = float32(a)/4 - 1
	}
	return out
}

// upTo returns 0, 1, ... n-1.
func upTo(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = i
	}
	return out
}

func check(t *testing.T, f *File, name string, shape []int, want []float32) {
	t.Helper()
	a, err := f.ReadAF32(name)
	if err != nil {
		t.Errorf("ReadAF32(%q): %v", name, err)
		return
	}
	if !slices.Equal(a.Shape, shape) || !slices.Equal(a.V, want) {
		t.Errorf("%q is %v %v, want %v %v", name, a.Shape, a.V, shape, want)
	}
}

// TestTensor reads a file that is just a tensor.
func TestTensor(t *testing.T) {
	f, err := open(t, "testdata/tensor.pt")
	if err != nil {
		t.Fatal(err)
	}
	if got := f.Names(); !slices.Equal(got, []string{""}) {
		t.Errorf("Names() = %q", got)
	}
	check(t, f, "", []int{5, 1, 3}, ramp(upTo(15)...))
}

func TestNested(t *testing.T) {
	f, err := open(t, "testdata/nested.pt")
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		"3.0", "dtypes.0", "dtypes.1", "dtypes.2", "dtypes.3", "empty",
		"net.0.bias", "net.0.weight", "net.1.bias", "net.1.weight", "params.p",
		"scalar", "views.base", "views.permute", "views.slice", "views.transpose",
	}
	if got := f.Names(); !slices.Equal(got, want) {
		t.Errorf("Names() = %q, want %q", got, want)
	}
	check(t, f, "3.0", []int{1}, ramp(0))
	check(t, f, "net.0.weight", []int{2, 3}, ramp(upTo(6)...))
	check(t, f, "net.1.bias", []int{2}, ramp(upTo(2)...))
	check(t, f, "params.p", []int{2, 2}, ramp(upTo(4)...))
	check(t, f, "scalar", []int{}, []float32{2.5})

	check(t, f, "views.base", []int{4, 6}, ramp(upTo(24)...))
	var transpose, permute []int
	for i := range 6 {
		for j := range 4 {
			transpose = append(transpose, j*6+i)
		}
	}
	for i := range 4 {
		for j := range 2 {
			for k := range 3 {
				permute = append(permute, (j*3+k)*4+i)
			}
		}
	}
	check(t, f, "views.transpose", []int{6, 4}, ramp(transpose...))
	check(t, f, "views.slice", []int{2, 3}, ramp(6, 8, 10, 12, 14, 16))
	check(t, f, "views.permute", []int{4, 2, 3}, ramp(permute...))

	for i, dtype := range []string{"F16", "BF16", "F64"} {
		name := "dtypes." + string(rune('0'+i))
		if got := f.Tensors[name].DType; got != dtype {
			t.Errorf("%s is %s, want %s", name, got, dtype)
		}
		check(t, f, name, []int{3, 3}, ramp(upTo(9)...))
	}
	for name, want := range map[string]string{
		"dtypes.3": "unsupported dtype I64",
		"empty":    "zero elements",
		"absent":   "no tensor",
	} {
		if _, err := f.ReadAF32(name); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("ReadAF32(%q) gave error %v, want %q", name, err, want)
		}
	}
}

func TestRefused(t *testing.T) {
	for name, want := range map[string]string{
		"legacy.pt":   "not a PyTorch file in the zip format",
		"module.pt":   `"torch.nn.modules.linear.Linear", which isn't supported`,
		"expanded.pt": "more elements",
	} {
		if _, err := open(t, "testdata/"+name); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s gave error %v, want %q", name, err, want)
		}
	}
}

// archive makes a PyTorch file with the given pickle and one storage, "0", of
// 4 float32s.
func archive(t testing.TB, pickle string) []byte {
	t.Helper()
	var buf bytes.Buffer
	z := zip.NewWriter(&buf)
	for _, e := range []struct{ name, data string }{
		{"a/data.pkl", pickle}, {"a/data/0", strings.Repeat("\x00\x00\x80\x3f", 4)},
	} {
		w, err := z.CreateHeader(&zip.FileHeader{Name: e.name, Method: zip.Store})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(e.data)); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func pint(v int) string {
	return "J" + string(binary.LittleEndian.AppendUint32(nil, uint32(int32(v))))
}

func pstr(s string) string {
	return "X" + string(binary.LittleEndian.AppendUint32(nil, uint32(len(s)))) + s
}

// ptensor pickles a one-dimensional tensor in the storage key.
func ptensor(key string, offset, n, stride int) string {
	return "ctorch._utils\n_rebuild_tensor_v2\n(" +
		"(" + pstr("storage") + "ctorch\nFloatStorage\n" + pstr(key) + pstr("cpu") + pint(4) + "tQ" +
		pint(offset) + pint(n) + "\x85" + pint(stride) + "\x85\x89NtR"
}

// TestMalformed checks pickles that PyTorch wouldn't write.
func TestMalformed(t *testing.T) {
	// A dict holding itself, and 60 nested lists that each hold the last
	// one twice.
	cycle := "}q\x00" + pstr("x") + "h\x00s."
	bomb := "]q\x00" + strings.Repeat("0]h\x00ah\x00aq\x00", 60) + "."
	bomb = strings.ReplaceAll(bomb, "0]", "]") // keep each list on the stack
	for _, c := range []struct{ name, pickle, want string }{
		{"code", "cos\nsystem\n" + pstr("true") + "\x85R.", `"os.system"`},
		{"storage", ptensor("1", 0, 4, 1) + ".", "no storage"},
		{"long", ptensor("0", 0, 5, 1) + ".", "more elements"},
		{"offset", ptensor("0", 1, 4, 1) + ".", "past its end"},
		{"stride", ptensor("0", 0, 3, 2) + ".", "past its end"},
		{"huge stride", ptensor("0", 0, 3, math.MaxInt32) + ".", "past its end"},
		{"negative stride", ptensor("0", 3, 4, -1) + ".", "invalid"},
		{"negative size", ptensor("0", 0, -1, 1) + ".", "invalid"},
		{"negative offset", ptensor("0", -1, 1, 1) + ".", "invalid"},
		{"empty stack", ".", "stack is empty"},
		{"below a mark", "N(\x85.", "stack is empty"},
		{"no mark", "Nt.", "no mark"},
		{"no memo", "h\x05.", "memoized"},
		{"truncated", "X\xff\xff\xff\xff", "unexpected EOF"},
		{"no stop", "N", "unexpected EOF"},
		{"key", "}]Ns.", "dict key"},
		{"protocol", "\x80\x04N.", "protocol 4"},
		{"cycle", cycle, "nested too deeply"},
		{"bomb", bomb, "too many items"},
	} {
		data := archive(t, c.pickle)
		if _, err := Open(bytes.NewReader(data), int64(len(data))); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s gave error %v, want %q", c.name, err, c.want)
		}
	}
	data := archive(t, ptensor("0", 1, 3, 1)+".")
	f, err := Open(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	check(t, f, "", []int{3}, []float32{1, 1, 1})
}

// FuzzUnpickle checks that no pickle makes Open or ReadAF32 panic.
func FuzzUnpickle(f *testing.F) {
	f.Add([]byte(ptensor("0", 1, 3, 1) + "."))
	f.Add([]byte("}q\x00(" + pstr("a") + ptensor("0", 0, 2, 2) + pstr("b") + "]N\x88\x86au."))
	f.Add([]byte("ccollections\nOrderedDict\n)R}b."))
	f.Fuzz(func(t *testing.T, pickle []byte) {
		data := archive(t, string(pickle))
		file, err := Open(bytes.NewReader(data), int64(len(data)))
		if err != nil {
			return
		}
		for name := range file.Tensors {
			file.ReadAF32(name)
		}
	})
}
