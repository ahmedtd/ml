package llm

import (
	"encoding/json/jsontext"
	"testing"
)

func TestPythonJSON(t *testing.T) {
	for in, want := range map[string]string{
		`{"b":1,"a":[true,null,"x"],"c":{}}`:           `{"b": 1, "a": [true, null, "x"], "c": {}}`,
		` { "k" : [ [ ] , { "x" : 1.50 } ] } `:         `{"k": [[], {"x": 1.50}]}`,
		`"caf\u00e9 \"q\" \\ \n\t\u0001 </> & \u2028"`: `"café \"q\" \\ \n\t\u0001 </> & ` + "\u2028" + `"`,
		`42`: `42`,
	} {
		got, err := PythonJSON(jsontext.Value(in))
		if err != nil {
			t.Errorf("%s: %v", in, err)
			continue
		}
		if got != want {
			t.Errorf("%s:\n got %s\nwant %s", in, got, want)
		}
	}
	if _, err := PythonJSON(jsontext.Value(`{"a":`)); err == nil {
		t.Error("no error for invalid JSON")
	}
}
