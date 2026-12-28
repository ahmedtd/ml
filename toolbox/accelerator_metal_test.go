//go:build darwin && arm64

package toolbox

import (
	"errors"
	"testing"

	"github.com/ahmedtd/ml/toolbox/mtlops"
)

var _ Accelerator = (*mtlops.Accelerator)(nil)

func init() {
	platformAccelerators = append(platformAccelerators, func(t *testing.T) (string, Accelerator) {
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
