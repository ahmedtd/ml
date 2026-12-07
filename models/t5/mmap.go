//go:build unix

package t5

import "github.com/ahmedtd/ml/toolbox/array"

// LoadMapped is Load for a mapped file. F16 weights are used in place
// rather than copied to the heap, so f must stay open until NewEncoder has
// uploaded them.
func LoadMapped(f *array.MappedSafeTensors, cfg Config) (*Model, error) {
	return load(f.SafeTensorsFile, f.View16, cfg)
}
