package vkops

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/vkops/vk"
)

// ErrNoDevice is returned (wrapped) by NewAccelerator when there's no
// suitable Vulkan device, or no Vulkan at all, as opposed to a failure to set
// one up.
var ErrNoDevice = errors.New("no Vulkan device available")

// DeviceInfo describes the device an Accelerator runs on.
type DeviceInfo struct {
	Name       string
	VendorID   uint32
	DeviceID   uint32
	DeviceType string
	// APIVersion is the device's Vulkan version, as "1.4".
	APIVersion string

	// CooperativeMatrix is whether the bfloat16 cooperative matrix kernels
	// run on it.  See SetBF16.
	CooperativeMatrix bool

	// Float8CooperativeMatrix is whether the device has 8-bit float
	// cooperative matrices (VK_EXT_shader_float8), which are enabled if so.
	// No kernel uses them yet.
	Float8CooperativeMatrix bool
}

// device is an open Vulkan device, and what we know of it.
type device struct {
	inst *vk.InstanceFuncs
	// apiVersion is the Vulkan version the instance asked for.
	apiVersion uint32
	pd         vk.PhysicalDevice
	d          *vk.DeviceFuncs
	queue      vk.Queue
	family     uint32

	props    vk.PhysicalDeviceProperties
	memProps vk.PhysicalDeviceMemoryProperties
	info     DeviceInfo

	// maxBufferSize and maxAllocationSize bound a buffer and an allocation,
	// in bytes.
	maxBufferSize, maxAllocationSize uint64

	// budget is whether VK_EXT_memory_budget is enabled.
	budget bool
	// zeroInitWorkgroup is whether the shaderZeroInitializeWorkgroupMemory
	// feature is enabled, so that naga needn't zero workgroup memory itself.
	zeroInitWorkgroup bool
	// coop is whether the cooperative matrix kernels can run: see
	// coopRequirements.
	coop bool
}

// openDevice creates an instance and opens the device that opts select.
func openDevice(opts *Options) (_ *device, retErr error) {
	g, err := vk.LoadGlobal()
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrNoDevice, err)
	}
	loaderVersion := g.EnumerateInstanceVersion()
	if loaderVersion < vk.MakeAPIVersion(1, 2, 0) {
		return nil, fmt.Errorf("%w: the Vulkan loader supports version %d.%d, but we need 1.2", ErrNoDevice, vk.APIVersionMajor(loaderVersion), vk.APIVersionMinor(loaderVersion))
	}
	// The version we ask for, which bounds the core features we may use.
	apiVersion := min(loaderVersion&^0xfff, vk.MakeAPIVersion(1, 4, 0))

	var layers []string
	if opts.Validation || os.Getenv("VKOPS_VALIDATION") != "" {
		avail, err := g.EnumerateInstanceLayerProperties()
		if err != nil {
			return nil, err
		}
		if !slices.ContainsFunc(avail, func(l vk.LayerProperties) bool { return vk.GoString(l.LayerName[:]) == vk.KhronosValidationLayerName }) {
			return nil, fmt.Errorf("validation was requested, but %s isn't installed", vk.KhronosValidationLayerName)
		}
		layers = append(layers, vk.KhronosValidationLayerName)
	}
	app := &vk.ApplicationInfo{
		SType:            vk.StructureTypeApplicationInfo,
		PApplicationName: vk.CString("vkops"),
		PEngineName:      vk.CString("github.com/ahmedtd/ml"),
		APIVersion:       apiVersion,
	}
	// If asked, list portability drivers too, such as MoltenVK on macOS,
	// which the loader hides from instances that don't ask for them.
	var instExts []string
	var instFlags vk.Flags
	availExts, err := g.EnumerateInstanceExtensionProperties()
	if err != nil {
		return nil, err
	}
	portability := opts.Portability || os.Getenv("VKOPS_PORTABILITY") != ""
	if portability && slices.ContainsFunc(availExts, func(e vk.ExtensionProperties) bool {
		return vk.GoString(e.ExtensionName[:]) == vk.KHRPortabilityEnumerationExtensionName
	}) {
		instExts = append(instExts, vk.KHRPortabilityEnumerationExtensionName)
		instFlags |= vk.InstanceCreateEnumeratePortabilityBitKHR
	}
	inst, err := g.CreateInstance(&vk.InstanceCreateInfo{
		SType:                   vk.StructureTypeInstanceCreateInfo,
		Flags:                   instFlags,
		PApplicationInfo:        app,
		EnabledLayerCount:       uint32(len(layers)),
		PPEnabledLayerNames:     vk.CStrings(layers),
		EnabledExtensionCount:   uint32(len(instExts)),
		PPEnabledExtensionNames: vk.CStrings(instExts),
	})
	if err != nil {
		if errors.As(err, new(*vk.Error)) {
			return nil, fmt.Errorf("%w: %w", ErrNoDevice, err)
		}
		return nil, err
	}
	dev := &device{inst: inst, apiVersion: apiVersion}
	defer func() {
		if retErr != nil {
			dev.close()
		}
	}()

	pds, err := inst.EnumeratePhysicalDevices()
	if err != nil {
		return nil, err
	}
	var reasons []string
	best := -1
	for _, pd := range pds {
		props := &vk.PhysicalDeviceProperties2{SType: vk.StructureTypePhysicalDeviceProperties2}
		inst.GetPhysicalDeviceProperties2(pd, props)
		p := props.Properties
		name := vk.GoString(p.DeviceName[:])
		if opts.Device != "" && !strings.Contains(strings.ToLower(name), strings.ToLower(opts.Device)) {
			continue
		}
		if why := unsuitable(inst, pd, &p, apiVersion); why != "" {
			reasons = append(reasons, name+": "+why)
			continue
		}
		if rank := deviceRank(p.DeviceType); best < 0 || rank > deviceRank(dev.props.DeviceType) {
			best, dev.pd, dev.props = rank, pd, p
		}
	}
	if best < 0 {
		why := "none found"
		if opts.Device != "" {
			why = fmt.Sprintf("none matching %q", opts.Device)
		}
		if len(reasons) > 0 {
			why = strings.Join(reasons, "; ")
		}
		return nil, fmt.Errorf("%w: %s", ErrNoDevice, why)
	}
	if err := dev.create(); err != nil {
		return nil, err
	}
	return dev, nil
}

// deviceRank orders device types by preference: discrete GPUs first, CPUs
// last.
func deviceRank(t uint32) int {
	switch t {
	case vk.PhysicalDeviceTypeDiscreteGPU:
		return 4
	case vk.PhysicalDeviceTypeIntegratedGPU:
		return 3
	case vk.PhysicalDeviceTypeVirtualGPU:
		return 2
	case vk.PhysicalDeviceTypeCPU:
		return 0
	}
	return 1
}

// unsuitable returns why pd can't be used, or "".
func unsuitable(inst *vk.InstanceFuncs, pd vk.PhysicalDevice, p *vk.PhysicalDeviceProperties, apiVersion uint32) string {
	if p.APIVersion < vk.MakeAPIVersion(1, 2, 0) {
		return fmt.Sprintf("Vulkan %d.%d, but we need 1.2", vk.APIVersionMajor(p.APIVersion), vk.APIVersionMinor(p.APIVersion))
	}
	if _, ok := computeFamily(inst, pd); !ok {
		return "no compute queue"
	}
	exts, err := deviceExtensions(inst, pd)
	if err != nil {
		return err.Error()
	}
	if min(p.APIVersion, apiVersion) < vk.MakeAPIVersion(1, 4, 0) && !exts[vk.KHRPushDescriptorExtensionName] {
		return "no push descriptors (Vulkan 1.4, or " + vk.KHRPushDescriptorExtensionName + ")"
	}
	v12 := &vk.PhysicalDeviceVulkan12Features{SType: vk.StructureTypePhysicalDeviceVulkan12Features}
	inst.GetPhysicalDeviceFeatures2(pd, &vk.PhysicalDeviceFeatures2{SType: vk.StructureTypePhysicalDeviceFeatures2, PNext: unsafe.Pointer(v12)})
	if v12.TimelineSemaphore == 0 {
		return "no timeline semaphores"
	}
	return ""
}

// computeFamily returns the queue family to use: one with compute, and
// preferably graphics too, which is the driver's main queue.
func computeFamily(inst *vk.InstanceFuncs, pd vk.PhysicalDevice) (uint32, bool) {
	families := inst.GetPhysicalDeviceQueueFamilyProperties(pd)
	found, ok := uint32(0), false
	for i, f := range families {
		if f.QueueFlags&vk.QueueComputeBit == 0 || f.QueueCount == 0 {
			continue
		}
		if !ok || f.QueueFlags&vk.QueueGraphicsBit != 0 {
			found, ok = uint32(i), true
		}
		if f.QueueFlags&vk.QueueGraphicsBit != 0 {
			break
		}
	}
	return found, ok
}

func deviceExtensions(inst *vk.InstanceFuncs, pd vk.PhysicalDevice) (map[string]bool, error) {
	props, err := inst.EnumerateDeviceExtensionProperties(pd)
	if err != nil {
		return nil, err
	}
	exts := map[string]bool{}
	for _, e := range props {
		exts[vk.GoString(e.ExtensionName[:])] = true
	}
	return exts, nil
}

// features are the feature structs we query and enable, chained together.
type features struct {
	f2       vk.PhysicalDeviceFeatures2
	v11      vk.PhysicalDeviceVulkan11Features
	v12      vk.PhysicalDeviceVulkan12Features
	v13      vk.PhysicalDeviceVulkan13Features
	coop     vk.PhysicalDeviceCooperativeMatrixFeatures
	bfloat16 vk.PhysicalDeviceShaderBfloat16Features
	float8   vk.PhysicalDeviceShaderFloat8Features
}

// chain links the structs for the device's version and extensions, and
// returns the head.
func (f *features) chain(apiVersion uint32, exts map[string]bool) *vk.PhysicalDeviceFeatures2 {
	f.f2.SType = vk.StructureTypePhysicalDeviceFeatures2
	f.v11.SType = vk.StructureTypePhysicalDeviceVulkan11Features
	f.v12.SType = vk.StructureTypePhysicalDeviceVulkan12Features
	f.v13.SType = vk.StructureTypePhysicalDeviceVulkan13Features
	f.coop.SType = vk.StructureTypePhysicalDeviceCooperativeMatrixFeatures
	f.bfloat16.SType = vk.StructureTypePhysicalDeviceShaderBfloat16Features
	f.float8.SType = vk.StructureTypePhysicalDeviceShaderFloat8Features
	next := &f.f2.PNext
	link := func(s unsafe.Pointer, pnext *unsafe.Pointer) {
		*next = s
		next = pnext
	}
	link(unsafe.Pointer(&f.v11), &f.v11.PNext)
	link(unsafe.Pointer(&f.v12), &f.v12.PNext)
	if apiVersion >= vk.MakeAPIVersion(1, 3, 0) {
		link(unsafe.Pointer(&f.v13), &f.v13.PNext)
	}
	if exts[vk.KHRCooperativeMatrixExtensionName] {
		link(unsafe.Pointer(&f.coop), &f.coop.PNext)
	}
	if exts[vk.KHRShaderBfloat16ExtensionName] {
		link(unsafe.Pointer(&f.bfloat16), &f.bfloat16.PNext)
	}
	if exts[vk.EXTShaderFloat8ExtensionName] {
		link(unsafe.Pointer(&f.float8), &f.float8.PNext)
	}
	return &f.f2
}

// create opens dev.pd.
func (dev *device) create() error {
	inst, pd := dev.inst, dev.pd
	p := &dev.props
	dev.family, _ = computeFamily(inst, pd)
	exts, err := deviceExtensions(inst, pd)
	if err != nil {
		return err
	}

	// What the device has.
	var have features
	inst.GetPhysicalDeviceFeatures2(pd, have.chain(p.APIVersion, exts))

	var subgroup vk.PhysicalDeviceSubgroupProperties
	var sizeControl vk.PhysicalDeviceSubgroupSizeControlProperties
	var m3 vk.PhysicalDeviceMaintenance3Properties
	var m4 vk.PhysicalDeviceMaintenance4Properties
	subgroup.SType = vk.StructureTypePhysicalDeviceSubgroupProperties
	sizeControl.SType = vk.StructureTypePhysicalDeviceSubgroupSizeControlProperties
	m3.SType = vk.StructureTypePhysicalDeviceMaintenance3Properties
	m4.SType = vk.StructureTypePhysicalDeviceMaintenance4Properties
	props2 := &vk.PhysicalDeviceProperties2{SType: vk.StructureTypePhysicalDeviceProperties2, PNext: unsafe.Pointer(&subgroup)}
	subgroup.PNext = unsafe.Pointer(&m3)
	if p.APIVersion >= vk.MakeAPIVersion(1, 3, 0) {
		m3.PNext = unsafe.Pointer(&sizeControl)
		sizeControl.PNext = unsafe.Pointer(&m4)
	}
	inst.GetPhysicalDeviceProperties2(pd, props2)
	dev.maxAllocationSize = uint64(m3.MaxMemoryAllocationSize)
	dev.maxBufferSize = uint64(m4.MaxBufferSize)
	if dev.maxBufferSize == 0 {
		// Before maintenance4, a buffer is bounded only by memory.
		dev.maxBufferSize = dev.maxAllocationSize
	}

	memProps := &vk.PhysicalDeviceMemoryProperties2{SType: vk.StructureTypePhysicalDeviceMemoryProperties2}
	inst.GetPhysicalDeviceMemoryProperties2(pd, memProps)
	dev.memProps = memProps.MemoryProperties

	// What we enable.
	var want features
	wantHead := want.chain(p.APIVersion, exts)
	want.v12.TimelineSemaphore = vk.True
	enable := []string{}
	// Push descriptors are core in Vulkan 1.4, but only if we asked for
	// 1.4, so the extension is enabled wherever there is one.
	if exts[vk.KHRPushDescriptorExtensionName] {
		enable = append(enable, vk.KHRPushDescriptorExtensionName)
	}
	// The spec requires enabling it wherever it's offered.
	if exts[vk.KHRPortabilitySubsetExtensionName] {
		enable = append(enable, vk.KHRPortabilitySubsetExtensionName)
	}
	if exts[vk.EXTMemoryBudgetExtensionName] {
		enable = append(enable, vk.EXTMemoryBudgetExtensionName)
		dev.budget = true
	}
	// MoltenVK claims the feature, but SPIRV-Cross's MSL for it refers to an
	// undeclared gl_WorkGroupSize, so portability drivers get the polyfill.
	if have.v13.ShaderZeroInitializeWorkgroupMemory != 0 && !exts[vk.KHRPortabilitySubsetExtensionName] {
		want.v13.ShaderZeroInitializeWorkgroupMemory = vk.True
		dev.zeroInitWorkgroup = true
	}
	// Harmless where unused, and what any 16-bit kernel would need.
	want.v11.StorageBuffer16BitAccess = have.v11.StorageBuffer16BitAccess
	want.v12.StorageBuffer8BitAccess = have.v12.StorageBuffer8BitAccess
	want.v12.ShaderFloat16 = have.v12.ShaderFloat16

	// The loader aborts if a driver without the extension is asked.
	var coopProps []vk.CooperativeMatrixProperties
	if exts[vk.KHRCooperativeMatrixExtensionName] {
		coopProps, err = inst.GetPhysicalDeviceCooperativeMatrixProperties(pd)
		if err != nil {
			return err
		}
	}
	if why := coopRequirements(p, exts, &have, &sizeControl, &subgroup, coopProps); why == "" {
		dev.coop = true
		enable = append(enable, vk.KHRCooperativeMatrixExtensionName, vk.KHRShaderBfloat16ExtensionName)
		want.coop.CooperativeMatrix = vk.True
		want.bfloat16.ShaderBFloat16Type = vk.True
		want.bfloat16.ShaderBFloat16CooperativeMatrix = vk.True
		want.v12.VulkanMemoryModel = vk.True
		want.v13.SubgroupSizeControl = vk.True
		want.v13.ComputeFullSubgroups = vk.True
		if have.float8.ShaderFloat8CooperativeMatrix != 0 {
			enable = append(enable, vk.EXTShaderFloat8ExtensionName)
			want.float8.ShaderFloat8 = vk.True
			want.float8.ShaderFloat8CooperativeMatrix = vk.True
			dev.info.Float8CooperativeMatrix = true
		}
	}
	// The extensions whose structs are chained but that aren't enabled must
	// be taken out of the chain.
	unchain(wantHead, enable)

	priority := float32(1)
	queueInfo := &vk.DeviceQueueCreateInfo{
		SType:            vk.StructureTypeDeviceQueueCreateInfo,
		QueueFamilyIndex: dev.family,
		QueueCount:       1,
		PQueuePriorities: &priority,
	}
	dev.d, err = inst.CreateDevice(pd, &vk.DeviceCreateInfo{
		SType:                   vk.StructureTypeDeviceCreateInfo,
		PNext:                   unsafe.Pointer(wantHead),
		QueueCreateInfoCount:    1,
		PQueueCreateInfos:       queueInfo,
		EnabledExtensionCount:   uint32(len(enable)),
		PPEnabledExtensionNames: vk.CStrings(enable),
	})
	if err != nil {
		return fmt.Errorf("while creating Vulkan device: %w", err)
	}
	dev.queue = dev.d.GetDeviceQueue(dev.family, 0)

	dev.info.Name = vk.GoString(p.DeviceName[:])
	dev.info.VendorID = p.VendorID
	dev.info.DeviceID = p.DeviceID
	dev.info.DeviceType = map[uint32]string{
		vk.PhysicalDeviceTypeIntegratedGPU: "integrated GPU",
		vk.PhysicalDeviceTypeDiscreteGPU:   "discrete GPU",
		vk.PhysicalDeviceTypeVirtualGPU:    "virtual GPU",
		vk.PhysicalDeviceTypeCPU:           "CPU",
	}[p.DeviceType]
	if dev.info.DeviceType == "" {
		dev.info.DeviceType = "other"
	}
	dev.info.APIVersion = fmt.Sprintf("%d.%d", vk.APIVersionMajor(p.APIVersion), vk.APIVersionMinor(p.APIVersion))
	dev.info.CooperativeMatrix = dev.coop
	return nil
}

// unchain removes the extension feature structs that aren't for an
// extension in enabled from the chain starting at head.
func unchain(head *vk.PhysicalDeviceFeatures2, enabled []string) {
	drop := map[vk.StructureType]bool{}
	for st, ext := range map[vk.StructureType]string{
		vk.StructureTypePhysicalDeviceCooperativeMatrixFeatures: vk.KHRCooperativeMatrixExtensionName,
		vk.StructureTypePhysicalDeviceShaderBfloat16Features:    vk.KHRShaderBfloat16ExtensionName,
		vk.StructureTypePhysicalDeviceShaderFloat8Features:      vk.EXTShaderFloat8ExtensionName,
	} {
		drop[st] = !slices.Contains(enabled, ext)
	}
	// Every struct in the chain starts with sType and pNext.
	type base struct {
		SType vk.StructureType
		PNext unsafe.Pointer
	}
	prev := (*base)(unsafe.Pointer(head))
	for prev.PNext != nil {
		cur := (*base)(prev.PNext)
		if drop[cur.SType] {
			prev.PNext = cur.PNext
			continue
		}
		prev = cur
	}
}

// coopRequirements returns why the cooperative matrix kernels can't run on
// a device, or "".  They're the SPIR-V of coopmat.comp in wgpuops: 16x16x16
// bfloat16 products into float32, with workgroups of 4 full subgroups of 32.
func coopRequirements(p *vk.PhysicalDeviceProperties, exts map[string]bool, have *features, sizeControl *vk.PhysicalDeviceSubgroupSizeControlProperties, subgroup *vk.PhysicalDeviceSubgroupProperties, coopProps []vk.CooperativeMatrixProperties) string {
	switch {
	case p.APIVersion < vk.MakeAPIVersion(1, 3, 0):
		return "Vulkan 1.3 needed"
	case !exts[vk.KHRCooperativeMatrixExtensionName] || have.coop.CooperativeMatrix == 0:
		return "no cooperative matrices"
	case !exts[vk.KHRShaderBfloat16ExtensionName] || have.bfloat16.ShaderBFloat16Type == 0 || have.bfloat16.ShaderBFloat16CooperativeMatrix == 0:
		return "no bfloat16 cooperative matrices"
	case have.v12.VulkanMemoryModel == 0:
		return "no Vulkan memory model"
	case have.v11.StorageBuffer16BitAccess == 0:
		return "no 16-bit storage"
	case have.v13.SubgroupSizeControl == 0 || have.v13.ComputeFullSubgroups == 0:
		return "no subgroup size control"
	case subgroup.SupportedOperations&vk.SubgroupFeatureBasicBit == 0:
		return "no basic subgroup operations"
	case sizeControl.MinSubgroupSize > coopSubgroupSize || sizeControl.MaxSubgroupSize < coopSubgroupSize ||
		sizeControl.RequiredSubgroupSizeStages&vk.ShaderStageComputeBit == 0:
		return fmt.Sprintf("can't require subgroups of %d", coopSubgroupSize)
	}
	for _, c := range coopProps {
		if c.MSize == 16 && c.NSize == 16 && c.KSize == 16 &&
			c.AType == vk.ComponentTypeBfloat16 && c.BType == vk.ComponentTypeBfloat16 &&
			c.CType == vk.ComponentTypeFloat32 && c.ResultType == vk.ComponentTypeFloat32 &&
			c.Scope == vk.ScopeSubgroup {
			return ""
		}
	}
	return "no 16x16x16 bfloat16 cooperative matrices"
}

// coopSubgroupSize is the subgroup size the cooperative matrix kernels are
// written for.
const coopSubgroupSize = 32

// close destroys the device and instance.
func (dev *device) close() {
	if dev.d != nil {
		dev.d.DestroyDevice()
		dev.d = nil
	}
	if dev.inst != nil {
		dev.inst.DestroyInstance()
		dev.inst = nil
	}
}

// availableMemory estimates the bytes of device-local memory that can still
// be allocated: the sum over device-local heaps of their budgets less their
// use.
func (dev *device) availableMemory() (uint64, bool) {
	if !dev.budget {
		return 0, false
	}
	budget := &vk.PhysicalDeviceMemoryBudgetProperties{SType: vk.StructureTypePhysicalDeviceMemoryBudgetProperties}
	props := &vk.PhysicalDeviceMemoryProperties2{SType: vk.StructureTypePhysicalDeviceMemoryProperties2, PNext: unsafe.Pointer(budget)}
	dev.inst.GetPhysicalDeviceMemoryProperties2(dev.pd, props)
	var total uint64
	mp := &props.MemoryProperties
	for i := range mp.MemoryHeapCount {
		if mp.MemoryHeaps[i].Flags&vk.MemoryHeapDeviceLocalBit == 0 {
			continue
		}
		if b, u := uint64(budget.HeapBudget[i]), uint64(budget.HeapUsage[i]); b > u {
			total += b - u
		}
	}
	return total, true
}
