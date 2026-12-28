//go:build darwin && arm64

package autograd

import (
	"errors"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/mtlops"
)

func init() {
	platformAccelerators = append(platformAccelerators, func(t testing.TB) (string, toolbox.Accelerator) {
		acc, err := mtlops.NewAccelerator(nil)
		if errors.Is(err, mtlops.ErrNoDevice) {
			t.Logf("Skipping Metal accelerator: %v", err)
			return "", nil
		}
		if err != nil {
			t.Fatalf("mtlops.NewAccelerator: %v", err)
		}
		t.Cleanup(acc.Close)
		return "metal", acc
	})
}
