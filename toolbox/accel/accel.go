// Package accel chooses a program's accelerator: the one its -accelerator
// flag names, or by default the first that works of Metal (mtlops, on Apple
// silicon), Vulkan (vkops), WebGPU (wgpuops) and the CPU (simdops).
package accel

import (
	"flag"
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/vkops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
	"github.com/gogpu/gputypes"
)

// Names are the accelerators, in the order Auto tries them.  On Apple
// silicon, "metal" comes first (see metal.go).
var Names = []string{"vulkan", "wgpu", "simd"}

// Auto is the name that chooses the first of Names that works.
const Auto = "auto"

// Flag defines the -accelerator flag in fs, or in flag.CommandLine if fs is
// nil, and returns its value, for Open.
func Flag(fs *flag.FlagSet) *string {
	if fs == nil {
		fs = flag.CommandLine
	}
	return fs.String("accelerator", Auto, "where to run the math: "+strings.Join(Names[:len(Names)-1], ", ")+" or simd (the CPU); auto is the first of those with a GPU, or else simd")
}

// Open opens the accelerator called name, one of Names or Auto, and returns
// it with a function that closes it, and a description of it, such as
// "vulkan (NVIDIA GeForce RTX 5080)".
//
// With Auto, it skips Vulkan and WebGPU devices that are really the CPU (such
// as Mesa's llvmpipe), which are slower than simd.  logf, if it isn't nil,
// is told why each one it skips was skipped.
func Open(name string, logf func(format string, args ...any)) (_ toolbox.Accelerator, closeFn func(), desc string, _ error) {
	if name != Auto {
		acc, closeFn, desc, err := open(name, false)
		if err != nil {
			return nil, nil, "", fmt.Errorf("while opening the %s accelerator: %w", name, err)
		}
		return acc, closeFn, desc, nil
	}
	for _, n := range Names {
		acc, closeFn, desc, err := open(n, true)
		if err == nil {
			return acc, closeFn, desc, nil
		}
		if logf != nil {
			logf("not using %s: %v", n, err)
		}
	}
	// simd can't fail, so this isn't reached.
	return nil, nil, "", fmt.Errorf("no accelerator works")
}

// open opens the accelerator called name.  If gpuOnly, a GPU backend whose
// device is the CPU is an error.
func open(name string, gpuOnly bool) (toolbox.Accelerator, func(), string, error) {
	switch name {
	case "vulkan":
		acc, err := vkops.NewAccelerator(nil)
		if err != nil {
			return nil, nil, "", err
		}
		info := acc.DeviceInfo()
		if gpuOnly && info.DeviceType == "CPU" {
			acc.Close()
			return nil, nil, "", fmt.Errorf("its device, %s, is the CPU", info.Name)
		}
		return acc, acc.Close, fmt.Sprintf("vulkan (%s)", info.Name), nil
	case "wgpu":
		acc, err := wgpuops.NewAccelerator(nil)
		if err != nil {
			return nil, nil, "", err
		}
		info := acc.AdapterInfo()
		if gpuOnly && info.DeviceType == gputypes.DeviceTypeCPU {
			acc.Close()
			return nil, nil, "", fmt.Errorf("its adapter, %s, is the CPU", info.Name)
		}
		return acc, acc.Close, fmt.Sprintf("wgpu (%s)", info.Name), nil
	case "simd":
		return simdops.Accelerator{}, func() {}, "simd (the CPU)", nil
	case "metal":
		return openMetal()
	}
	return nil, nil, "", fmt.Errorf("unknown accelerator %q: want %s or auto", name, strings.Join(Names, ", "))
}
