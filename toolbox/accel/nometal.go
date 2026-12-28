//go:build !(darwin && arm64)

package accel

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox"
)

func openMetal() (toolbox.Accelerator, func(), string, error) {
	return nil, nil, "", fmt.Errorf("metal is only for Apple silicon Macs")
}
