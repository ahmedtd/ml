//go:build amd64 || arm64

// Package vk is a small set of Vulkan bindings, enough for compute: no
// graphics, images or presentation.
//
// Like gogpu/wgpu's Vulkan backend, it doesn't use cgo.  It loads the Vulkan
// loader (libvulkan.so.1, vulkan-1.dll or libvulkan.dylib) at run time and
// calls it through github.com/go-webgpu/goffi, a pure Go FFI.  Every entry
// point but vkGetInstanceProcAddr is looked up through vkGetInstanceProcAddr
// or vkGetDeviceProcAddr, so device-level calls go straight to the driver.
//
// goffi's calls take a pointer to each argument's value, not the value: an
// argument that is itself a pointer is passed as a pointer to a variable
// holding it.  The wrappers here take care of that.  Memory that a call
// reads or writes through a pointer argument escapes to the Go heap, which
// the garbage collector doesn't move, and stays reachable for the call; it
// must not be kept by the driver past the call (no Vulkan call here does
// that).
package vk

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/go-webgpu/goffi/ffi"
	"github.com/go-webgpu/goffi/types"
)

// proc is a Vulkan entry point and the call interface for its signature.
type proc struct {
	fn  unsafe.Pointer
	cif *types.CallInterface
}

// call calls p, with ret receiving the result (nil for void), and args
// pointing to the arguments' values.  It panics if p wasn't loaded, which
// the loaders' callers prevent by checking the entry points they need.
func (p *proc) call(ret unsafe.Pointer, args ...unsafe.Pointer) {
	if p.fn == nil {
		panic("vk: call of an entry point that wasn't loaded")
	}
	if _, err := ffi.CallFunction(p.cif, p.fn, ret, args); err != nil {
		// Only a mismatch between the call and its signature fails here.
		panic(fmt.Sprintf("vk: %v", err))
	}
}

// loaded reports whether p was found.
func (p *proc) loaded() bool { return p.fn != nil }

var (
	initOnce sync.Once
	errInit  error
	lib      unsafe.Pointer

	getInstanceProcAddr proc

	// cifs holds the call interfaces by signature.  See signature.
	cifs   = map[string]*types.CallInterface{}
	cifsMu sync.Mutex
)

func libraryName() string {
	switch runtime.GOOS {
	case "windows":
		return "vulkan-1.dll"
	case "darwin":
		return "libvulkan.1.dylib"
	case "android":
		return "libvulkan.so"
	default:
		return "libvulkan.so.1"
	}
}

// Init loads the Vulkan loader.  It's safe to call more than once; only the
// first call does anything.
func Init() error {
	initOnce.Do(func() {
		name := libraryName()
		var err error
		lib, err = ffi.LoadLibrary(name)
		if err != nil {
			errInit = fmt.Errorf("while loading %s: %w", name, err)
			return
		}
		fn, err := ffi.GetSymbol(lib, "vkGetInstanceProcAddr")
		if err != nil {
			errInit = fmt.Errorf("%s has no vkGetInstanceProcAddr: %w", name, err)
			return
		}
		getInstanceProcAddr.fn = fn
		getInstanceProcAddr.cif, errInit = signature("P:hp")
	})
	return errInit
}

// signature returns the call interface for a signature written as
// "<result>:<arguments>", one letter for each:
//
//	v  void (results only)
//	i  int32 (VkResult)
//	u  uint32
//	U  uint64
//	h  a handle, dispatchable or not: 8 bytes on the platforms we support
//	p  a pointer
//	P  a pointer (results)
//
// Call interfaces are shared by every entry point with the same signature.
func signature(sig string) (*types.CallInterface, error) {
	cifsMu.Lock()
	defer cifsMu.Unlock()
	if c, ok := cifs[sig]; ok {
		return c, nil
	}
	res, args, ok := strings.Cut(sig, ":")
	if !ok || len(res) != 1 {
		return nil, fmt.Errorf("vk: bad signature %q", sig)
	}
	desc := func(c byte) *types.TypeDescriptor {
		switch c {
		case 'v':
			return types.VoidTypeDescriptor
		case 'i':
			return types.SInt32TypeDescriptor
		case 'u':
			return types.UInt32TypeDescriptor
		case 'U', 'h':
			return types.UInt64TypeDescriptor
		case 'p', 'P':
			return types.PointerTypeDescriptor
		}
		return nil
	}
	ret := desc(res[0])
	var argTypes []*types.TypeDescriptor
	for i := range len(args) {
		d := desc(args[i])
		if d == nil || d == types.VoidTypeDescriptor {
			return nil, fmt.Errorf("vk: bad signature %q", sig)
		}
		argTypes = append(argTypes, d)
	}
	if ret == nil {
		return nil, fmt.Errorf("vk: bad signature %q", sig)
	}
	c := &types.CallInterface{}
	if err := ffi.PrepareCallInterface(c, types.DefaultCall, ret, argTypes); err != nil {
		return nil, fmt.Errorf("vk: while preparing signature %q: %w", sig, err)
	}
	cifs[sig] = c
	return c, nil
}

// GetInstanceProcAddr looks up an entry point: a global one (such as
// vkCreateInstance) with instance 0, or an instance-level one.
func GetInstanceProcAddr(instance Instance, name string) unsafe.Pointer {
	var fn unsafe.Pointer
	cname := CString(name)
	getInstanceProcAddr.call(unsafe.Pointer(&fn), unsafe.Pointer(&instance), unsafe.Pointer(&cname))
	return fn
}

// procSpec names an entry point to load into a proc, with its signature.
type procSpec struct {
	p    *proc
	name string
	sig  string
	// alt is a name to try if name isn't found (for an extension's entry
	// point that has been promoted to core, or the reverse), or "".
	alt string
}

// load looks up each of specs with lookup.  It returns an error only for a
// bad signature: an entry point that isn't found is left nil, for the caller
// to check with loaded.
func load(lookup func(string) unsafe.Pointer, specs []procSpec) error {
	for _, s := range specs {
		c, err := signature(s.sig)
		if err != nil {
			return err
		}
		s.p.cif = c
		s.p.fn = lookup(s.name)
		if s.p.fn == nil && s.alt != "" {
			s.p.fn = lookup(s.alt)
		}
	}
	return nil
}

// missing returns the names of the specs that weren't found.
func missing(specs []procSpec) []string {
	var names []string
	for _, s := range specs {
		if !s.p.loaded() {
			names = append(names, s.name)
		}
	}
	return names
}
