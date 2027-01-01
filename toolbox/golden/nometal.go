//go:build !(darwin && arm64)

package golden

import (
	"testing"

	"github.com/ahmedtd/ml/toolbox"
)

// addMetal does nothing: mtlops is only for Apple silicon.
func addMetal(testing.TB, map[string]toolbox.Accelerator) {}
