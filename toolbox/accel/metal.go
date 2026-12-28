//go:build darwin && arm64

package accel

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/mtlops"
)

func init() {
	Names = append([]string{"metal"}, Names...)
}

func openMetal() (toolbox.Accelerator, func(), string, error) {
	acc, err := mtlops.NewAccelerator(nil)
	if err != nil {
		return nil, nil, "", err
	}
	return acc, acc.Close, fmt.Sprintf("metal (%s)", acc.DeviceInfo().Name), nil
}
