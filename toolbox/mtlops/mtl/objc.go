//go:build darwin && arm64

// Package mtl is a small set of Metal bindings, enough for compute: devices,
// buffers, libraries compiled from MSL source, compute pipelines and command
// buffers.
//
// Like package vk (and gogpu/wgpu's Metal backend), it doesn't use cgo.  It
// loads libobjc and Metal at run time and sends Objective-C messages through
// objc_msgSend, called with github.com/go-webgpu/goffi.  Each message's
// signature is prepared once (see sig), and each selector registered once.
//
// Objects returned by methods whose names begin with new, alloc or copy are
// owned by the caller, who must Release them; others are autoreleased, and
// the methods here that return them retain them, so that every Object here is
// owned.  Code that may create autoreleased objects runs in an autorelease
// pool (see WithPool), on a locked OS thread, so that they're freed.
package mtl

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/go-webgpu/goffi/ffi"
	"github.com/go-webgpu/goffi/types"
)

// Object is an Objective-C object: an id.
type Object struct{ p unsafe.Pointer }

// IsNil reports whether o is nil.
func (o Object) IsNil() bool { return o.p == nil }

// Size is MTLSize, passed by value.
type Size struct{ Width, Height, Depth uint64 }

var sizeType = &types.TypeDescriptor{
	Kind:    types.StructType,
	Members: []*types.TypeDescriptor{types.UInt64TypeDescriptor, types.UInt64TypeDescriptor, types.UInt64TypeDescriptor},
}

// Range is NSRange, passed by value.
type Range struct{ Location, Length uint64 }

var rangeType = &types.TypeDescriptor{
	Kind:    types.StructType,
	Members: []*types.TypeDescriptor{types.UInt64TypeDescriptor, types.UInt64TypeDescriptor},
}

var (
	initOnce sync.Once
	errInit  error

	fnGetClass, fnSelRegister, fnMsgSend unsafe.Pointer
	fnPoolPush, fnPoolPop                unsafe.Pointer
	fnCreateSystemDefaultDevice          unsafe.Pointer
)

// Init loads libobjc and Metal.  It's safe to call more than once; only the
// first call does anything.
func Init() error {
	initOnce.Do(func() { errInit = load() })
	return errInit
}

func load() error {
	libs := map[string]unsafe.Pointer{}
	for _, path := range []string{
		"/usr/lib/libobjc.A.dylib",
		"/System/Library/Frameworks/Foundation.framework/Foundation",
		"/System/Library/Frameworks/Metal.framework/Metal",
	} {
		lib, err := ffi.LoadLibrary(path)
		if err != nil {
			return fmt.Errorf("while loading %s: %w", path, err)
		}
		libs[path] = lib
	}
	objc, metal := libs["/usr/lib/libobjc.A.dylib"], libs["/System/Library/Frameworks/Metal.framework/Metal"]
	for _, s := range []struct {
		p    *unsafe.Pointer
		lib  unsafe.Pointer
		name string
	}{
		{&fnGetClass, objc, "objc_getClass"},
		{&fnSelRegister, objc, "sel_registerName"},
		{&fnMsgSend, objc, "objc_msgSend"},
		{&fnPoolPush, objc, "objc_autoreleasePoolPush"},
		{&fnPoolPop, objc, "objc_autoreleasePoolPop"},
		{&fnCreateSystemDefaultDevice, metal, "MTLCreateSystemDefaultDevice"},
	} {
		var err error
		if *s.p, err = ffi.GetSymbol(s.lib, s.name); err != nil {
			return fmt.Errorf("while looking up %s: %w", s.name, err)
		}
	}
	return nil
}

// sig is a prepared call signature, written as "<result>:<arguments>", one
// letter for each:
//
//	v  void (results only)
//	p  a pointer or object
//	U  uint64 (NSUInteger)
//	d  double
//	b  BOOL
//	S  Size
//	R  Range
type sig struct {
	spec string
	once sync.Once
	cif  types.CallInterface
}

func (s *sig) prepare() {
	s.once.Do(func() {
		desc := func(c byte) *types.TypeDescriptor {
			switch c {
			case 'v':
				return types.VoidTypeDescriptor
			case 'p':
				return types.PointerTypeDescriptor
			case 'U':
				return types.UInt64TypeDescriptor
			case 'd':
				return types.DoubleTypeDescriptor
			case 'b':
				return types.UInt8TypeDescriptor
			case 'S':
				return sizeType
			case 'R':
				return rangeType
			}
			panic(fmt.Sprintf("mtl: bad signature %q", s.spec))
		}
		var args []*types.TypeDescriptor
		for i := 2; i < len(s.spec); i++ {
			args = append(args, desc(s.spec[i]))
		}
		if err := ffi.PrepareCallInterface(&s.cif, types.DefaultCall, desc(s.spec[0]), args); err != nil {
			panic(fmt.Sprintf("mtl: while preparing %q: %v", s.spec, err))
		}
	})
}

// call calls fn with signature s; ret receives the result (nil for void),
// and args point to the arguments' values.
func (s *sig) call(fn unsafe.Pointer, ret unsafe.Pointer, args ...unsafe.Pointer) {
	s.prepare()
	if _, err := ffi.CallFunction(&s.cif, fn, ret, args); err != nil {
		panic(fmt.Sprintf("mtl: %v", err))
	}
}

// The signatures used.  Message signatures include the receiver and
// selector: "p:pp..." is a method returning an object.
var (
	sigP     = &sig{spec: "p:"}
	sigPP    = &sig{spec: "p:p"}
	sigV_P   = &sig{spec: "v:p"}
	msgP     = &sig{spec: "p:pp"}
	msgU     = &sig{spec: "U:pp"}
	msgD     = &sig{spec: "d:pp"}
	msgV     = &sig{spec: "v:pp"}
	msgP_P   = &sig{spec: "p:ppp"}
	msgP_U   = &sig{spec: "p:ppU"}
	msgB_U   = &sig{spec: "b:ppU"}
	msgV_P   = &sig{spec: "v:ppp"}
	msgV_U   = &sig{spec: "v:ppU"}
	msgV_B   = &sig{spec: "v:ppb"}
	msgP_PP  = &sig{spec: "p:pppp"}
	msgP_UU  = &sig{spec: "p:ppUU"}
	msgP_PPP = &sig{spec: "p:ppppp"}
	msgV_PUU = &sig{spec: "v:pppUU"}
	msgV_SS  = &sig{spec: "v:ppSS"}
)

// Sel is a registered selector.
type Sel struct {
	name string
	once sync.Once
	p    unsafe.Pointer
}

func (s *Sel) get() unsafe.Pointer {
	s.once.Do(func() {
		b := append([]byte(s.name), 0)
		p := unsafe.Pointer(&b[0])
		sigPP.call(fnSelRegister, unsafe.Pointer(&s.p), unsafe.Pointer(&p))
		runtime.KeepAlive(b)
	})
	return s.p
}

func sel(name string) *Sel { return &Sel{name: name} }

// Class returns the class called name, or 0.
func Class(name string) Object {
	b := append([]byte(name), 0)
	p := unsafe.Pointer(&b[0])
	var c Object
	sigPP.call(fnGetClass, unsafe.Pointer(&c), unsafe.Pointer(&p))
	runtime.KeepAlive(b)
	return c
}

// send sends o the message s with signature g; ret receives the result.
func send(g *sig, o Object, s *Sel, ret unsafe.Pointer, args ...unsafe.Pointer) {
	sp := s.get()
	all := make([]unsafe.Pointer, 0, 2+len(args))
	all = append(all, unsafe.Pointer(&o), unsafe.Pointer(&sp))
	all = append(all, args...)
	g.call(fnMsgSend, ret, all...)
}

func (o Object) sendP(s *Sel) Object {
	var r Object
	send(msgP, o, s, unsafe.Pointer(&r))
	return r
}

func (o Object) sendU(s *Sel) uint64 {
	var r uint64
	send(msgU, o, s, unsafe.Pointer(&r))
	return r
}

func (o Object) sendV(s *Sel) {
	send(msgV, o, s, nil)
}

var (
	selRetain               = sel("retain")
	selRelease              = sel("release")
	selAlloc                = sel("alloc")
	selInit                 = sel("init")
	selStringWithUTF8String = sel("stringWithUTF8String:")
	selUTF8String           = sel("UTF8String")
	selLocalizedDescription = sel("localizedDescription")
	selCount                = sel("count")
	selObjectAtIndex        = sel("objectAtIndex:")
)

// Retain retains o and returns it.
func (o Object) Retain() Object {
	if !o.IsNil() {
		o.sendP(selRetain)
	}
	return o
}

// Release releases o.  It's safe on 0.
func (o Object) Release() {
	if !o.IsNil() {
		o.sendV(selRelease)
	}
}

// WithPool runs f in an autorelease pool, on a locked OS thread.
func WithPool(f func()) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var pool unsafe.Pointer
	sigP.call(fnPoolPush, unsafe.Pointer(&pool))
	defer sigV_P.call(fnPoolPop, nil, unsafe.Pointer(&pool))
	f()
}

// nsString returns an autoreleased NSString holding s.
func nsString(s string) Object {
	b := append([]byte(s), 0)
	p := unsafe.Pointer(&b[0])
	var r Object
	send(msgP_P, Class("NSString"), selStringWithUTF8String, unsafe.Pointer(&r), unsafe.Pointer(&p))
	runtime.KeepAlive(b)
	return r
}

// goString returns the contents of NSString o.
func goString(o Object) string {
	if o.IsNil() {
		return ""
	}
	p := o.sendP(selUTF8String).p
	if p == nil {
		return ""
	}
	n := 0
	for *(*byte)(unsafe.Add(p, n)) != 0 {
		n++
	}
	return string(unsafe.Slice((*byte)(p), n))
}

// nsError returns NSError o as an error, or nil.
func nsError(o Object) error {
	if o.IsNil() {
		return nil
	}
	return fmt.Errorf("%s", goString(o.sendP(selLocalizedDescription)))
}
