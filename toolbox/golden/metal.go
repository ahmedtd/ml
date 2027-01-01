//go:build darwin && arm64

package golden

import (
	"errors"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/mtlops"
)

// addMetal adds the Metal accelerator to accs, if there's a device.
func addMetal(t testing.TB, accs map[string]toolbox.Accelerator) {
	t.Helper()
	acc, err := mtlops.NewAccelerator(nil)
	if errors.Is(err, mtlops.ErrNoDevice) {
		t.Logf("Skipping Metal accelerator: %v", err)
		return
	}
	if err != nil {
		t.Fatalf("mtlops.NewAccelerator: %v", err)
	}
	t.Cleanup(acc.Close)
	accs["metal"] = acc
}
