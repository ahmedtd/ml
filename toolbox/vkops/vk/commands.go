//go:build amd64 || arm64

package vk

import (
	"fmt"
	"strings"
	"unsafe"
)

// The wrappers below follow the C functions, except that they take no
// VkAllocationCallbacks (they always pass NULL), and take slices where a
// C function takes a count and an array.

// noAlloc is the NULL VkAllocationCallbacks pointer every call passes.
var noAlloc unsafe.Pointer

// Global holds the entry points that need no instance.
type Global struct {
	createInstance                       proc
	enumerateInstanceVersion             proc
	enumerateInstanceLayerProperties     proc
	enumerateInstanceExtensionProperties proc
}

// LoadGlobal loads the global entry points, after Init.
func LoadGlobal() (*Global, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	g := &Global{}
	specs := []procSpec{
		{&g.createInstance, "vkCreateInstance", "i:ppp", ""},
		{&g.enumerateInstanceVersion, "vkEnumerateInstanceVersion", "i:p", ""},
		{&g.enumerateInstanceLayerProperties, "vkEnumerateInstanceLayerProperties", "i:pp", ""},
		{&g.enumerateInstanceExtensionProperties, "vkEnumerateInstanceExtensionProperties", "i:ppp", ""},
	}
	if err := load(func(name string) unsafe.Pointer { return GetInstanceProcAddr(0, name) }, specs); err != nil {
		return nil, err
	}
	if m := missing(specs); len(m) > 0 {
		return nil, fmt.Errorf("the Vulkan loader lacks %s", strings.Join(m, ", "))
	}
	return g, nil
}

// EnumerateInstanceVersion returns the highest instance version the loader
// supports.
func (g *Global) EnumerateInstanceVersion() uint32 {
	var v uint32
	var r Result
	pv := &v
	g.enumerateInstanceVersion.call(unsafe.Pointer(&r), unsafe.Pointer(&pv))
	if r != Success {
		return MakeAPIVersion(1, 0, 0)
	}
	return v
}

// EnumerateInstanceLayerProperties lists the available layers.
func (g *Global) EnumerateInstanceLayerProperties() ([]LayerProperties, error) {
	for {
		var n uint32
		var r Result
		pn := &n
		var none *LayerProperties
		g.enumerateInstanceLayerProperties.call(unsafe.Pointer(&r), unsafe.Pointer(&pn), unsafe.Pointer(&none))
		if err := r.Check("vkEnumerateInstanceLayerProperties"); err != nil || n == 0 {
			return nil, err
		}
		props := make([]LayerProperties, n)
		p := &props[0]
		g.enumerateInstanceLayerProperties.call(unsafe.Pointer(&r), unsafe.Pointer(&pn), unsafe.Pointer(&p))
		if r == Incomplete {
			continue
		}
		return props[:n], r.Check("vkEnumerateInstanceLayerProperties")
	}
}

// EnumerateInstanceExtensionProperties lists the loader's instance
// extensions.
func (g *Global) EnumerateInstanceExtensionProperties() ([]ExtensionProperties, error) {
	for {
		var n uint32
		var r Result
		pn := &n
		var layer *byte
		var none *ExtensionProperties
		g.enumerateInstanceExtensionProperties.call(unsafe.Pointer(&r), unsafe.Pointer(&layer), unsafe.Pointer(&pn), unsafe.Pointer(&none))
		if err := r.Check("vkEnumerateInstanceExtensionProperties"); err != nil || n == 0 {
			return nil, err
		}
		props := make([]ExtensionProperties, n)
		p := &props[0]
		g.enumerateInstanceExtensionProperties.call(unsafe.Pointer(&r), unsafe.Pointer(&layer), unsafe.Pointer(&pn), unsafe.Pointer(&p))
		if r == Incomplete {
			continue
		}
		return props[:n], r.Check("vkEnumerateInstanceExtensionProperties")
	}
}

// CreateInstance creates an instance, and loads its entry points.
func (g *Global) CreateInstance(info *InstanceCreateInfo) (*InstanceFuncs, error) {
	var inst Instance
	var r Result
	pinst := &inst
	g.createInstance.call(unsafe.Pointer(&r), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pinst))
	if err := r.Check("vkCreateInstance"); err != nil {
		return nil, err
	}
	f := &InstanceFuncs{Handle: inst}
	if err := f.load(); err != nil {
		f.DestroyInstance()
		return nil, err
	}
	return f, nil
}

// InstanceFuncs holds an instance and its entry points.
type InstanceFuncs struct {
	Handle Instance

	destroyInstance                                 proc
	enumeratePhysicalDevices                        proc
	getPhysicalDeviceProperties2                    proc
	getPhysicalDeviceFeatures2                      proc
	getPhysicalDeviceQueueFamilyProperties          proc
	getPhysicalDeviceMemoryProperties2              proc
	enumerateDeviceExtensionProperties              proc
	createDevice                                    proc
	getDeviceProcAddr                               proc
	getPhysicalDeviceCooperativeMatrixPropertiesKHR proc
}

func (f *InstanceFuncs) load() error {
	required := []procSpec{
		{&f.destroyInstance, "vkDestroyInstance", "v:hp", ""},
		{&f.enumeratePhysicalDevices, "vkEnumeratePhysicalDevices", "i:hpp", ""},
		{&f.getPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2", "v:hp", "vkGetPhysicalDeviceProperties2KHR"},
		{&f.getPhysicalDeviceFeatures2, "vkGetPhysicalDeviceFeatures2", "v:hp", "vkGetPhysicalDeviceFeatures2KHR"},
		{&f.getPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties", "v:hpp", ""},
		{&f.getPhysicalDeviceMemoryProperties2, "vkGetPhysicalDeviceMemoryProperties2", "v:hp", "vkGetPhysicalDeviceMemoryProperties2KHR"},
		{&f.enumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties", "i:hppp", ""},
		{&f.createDevice, "vkCreateDevice", "i:hppp", ""},
		{&f.getDeviceProcAddr, "vkGetDeviceProcAddr", "P:hp", ""},
	}
	optional := []procSpec{
		{&f.getPhysicalDeviceCooperativeMatrixPropertiesKHR, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR", "i:hpp", ""},
	}
	lookup := func(name string) unsafe.Pointer { return GetInstanceProcAddr(f.Handle, name) }
	if err := load(lookup, append(required, optional...)); err != nil {
		return err
	}
	if m := missing(required); len(m) > 0 {
		return fmt.Errorf("the Vulkan instance lacks %s", strings.Join(m, ", "))
	}
	return nil
}

// DestroyInstance destroys the instance.
func (f *InstanceFuncs) DestroyInstance() {
	if f.destroyInstance.loaded() {
		f.destroyInstance.call(nil, unsafe.Pointer(&f.Handle), unsafe.Pointer(&noAlloc))
	}
}

// EnumeratePhysicalDevices lists the physical devices.
func (f *InstanceFuncs) EnumeratePhysicalDevices() ([]PhysicalDevice, error) {
	for {
		var n uint32
		var r Result
		pn := &n
		var none *PhysicalDevice
		f.enumeratePhysicalDevices.call(unsafe.Pointer(&r), unsafe.Pointer(&f.Handle), unsafe.Pointer(&pn), unsafe.Pointer(&none))
		if err := r.Check("vkEnumeratePhysicalDevices"); err != nil || n == 0 {
			return nil, err
		}
		devs := make([]PhysicalDevice, n)
		p := &devs[0]
		f.enumeratePhysicalDevices.call(unsafe.Pointer(&r), unsafe.Pointer(&f.Handle), unsafe.Pointer(&pn), unsafe.Pointer(&p))
		if r == Incomplete {
			continue
		}
		return devs[:n], r.Check("vkEnumeratePhysicalDevices")
	}
}

// GetPhysicalDeviceProperties2 fills in props and its chain.
func (f *InstanceFuncs) GetPhysicalDeviceProperties2(pd PhysicalDevice, props *PhysicalDeviceProperties2) {
	f.getPhysicalDeviceProperties2.call(nil, unsafe.Pointer(&pd), unsafe.Pointer(&props))
}

// GetPhysicalDeviceFeatures2 fills in features and its chain.
func (f *InstanceFuncs) GetPhysicalDeviceFeatures2(pd PhysicalDevice, features *PhysicalDeviceFeatures2) {
	f.getPhysicalDeviceFeatures2.call(nil, unsafe.Pointer(&pd), unsafe.Pointer(&features))
}

// GetPhysicalDeviceMemoryProperties2 fills in props and its chain.
func (f *InstanceFuncs) GetPhysicalDeviceMemoryProperties2(pd PhysicalDevice, props *PhysicalDeviceMemoryProperties2) {
	f.getPhysicalDeviceMemoryProperties2.call(nil, unsafe.Pointer(&pd), unsafe.Pointer(&props))
}

// GetPhysicalDeviceQueueFamilyProperties lists pd's queue families.
func (f *InstanceFuncs) GetPhysicalDeviceQueueFamilyProperties(pd PhysicalDevice) []QueueFamilyProperties {
	var n uint32
	pn := &n
	var none *QueueFamilyProperties
	f.getPhysicalDeviceQueueFamilyProperties.call(nil, unsafe.Pointer(&pd), unsafe.Pointer(&pn), unsafe.Pointer(&none))
	if n == 0 {
		return nil
	}
	props := make([]QueueFamilyProperties, n)
	p := &props[0]
	f.getPhysicalDeviceQueueFamilyProperties.call(nil, unsafe.Pointer(&pd), unsafe.Pointer(&pn), unsafe.Pointer(&p))
	return props[:n]
}

// EnumerateDeviceExtensionProperties lists pd's extensions.
func (f *InstanceFuncs) EnumerateDeviceExtensionProperties(pd PhysicalDevice) ([]ExtensionProperties, error) {
	for {
		var n uint32
		var r Result
		pn := &n
		var layer *byte
		var none *ExtensionProperties
		f.enumerateDeviceExtensionProperties.call(unsafe.Pointer(&r), unsafe.Pointer(&pd), unsafe.Pointer(&layer), unsafe.Pointer(&pn), unsafe.Pointer(&none))
		if err := r.Check("vkEnumerateDeviceExtensionProperties"); err != nil || n == 0 {
			return nil, err
		}
		props := make([]ExtensionProperties, n)
		p := &props[0]
		f.enumerateDeviceExtensionProperties.call(unsafe.Pointer(&r), unsafe.Pointer(&pd), unsafe.Pointer(&layer), unsafe.Pointer(&pn), unsafe.Pointer(&p))
		if r == Incomplete {
			continue
		}
		return props[:n], r.Check("vkEnumerateDeviceExtensionProperties")
	}
}

// HasCooperativeMatrixProperties reports whether the instance has
// vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR.
func (f *InstanceFuncs) HasCooperativeMatrixProperties() bool {
	return f.getPhysicalDeviceCooperativeMatrixPropertiesKHR.loaded()
}

// GetPhysicalDeviceCooperativeMatrixProperties lists the cooperative matrix
// configurations pd supports.
func (f *InstanceFuncs) GetPhysicalDeviceCooperativeMatrixProperties(pd PhysicalDevice) ([]CooperativeMatrixProperties, error) {
	if !f.HasCooperativeMatrixProperties() {
		return nil, nil
	}
	for {
		var n uint32
		var r Result
		pn := &n
		var none *CooperativeMatrixProperties
		f.getPhysicalDeviceCooperativeMatrixPropertiesKHR.call(unsafe.Pointer(&r), unsafe.Pointer(&pd), unsafe.Pointer(&pn), unsafe.Pointer(&none))
		if err := r.Check("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"); err != nil || n == 0 {
			return nil, err
		}
		props := make([]CooperativeMatrixProperties, n)
		for i := range props {
			props[i].SType = StructureTypeCooperativeMatrixProperties
		}
		p := &props[0]
		f.getPhysicalDeviceCooperativeMatrixPropertiesKHR.call(unsafe.Pointer(&r), unsafe.Pointer(&pd), unsafe.Pointer(&pn), unsafe.Pointer(&p))
		if r == Incomplete {
			continue
		}
		return props[:n], r.Check("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
	}
}

// CreateDevice creates a logical device, and loads its entry points.
func (f *InstanceFuncs) CreateDevice(pd PhysicalDevice, info *DeviceCreateInfo) (*DeviceFuncs, error) {
	var dev Device
	var r Result
	pdev := &dev
	f.createDevice.call(unsafe.Pointer(&r), unsafe.Pointer(&pd), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pdev))
	if err := r.Check("vkCreateDevice"); err != nil {
		return nil, err
	}
	d := &DeviceFuncs{Handle: dev}
	lookup := func(name string) unsafe.Pointer {
		var fn unsafe.Pointer
		cname := CString(name)
		f.getDeviceProcAddr.call(unsafe.Pointer(&fn), unsafe.Pointer(&dev), unsafe.Pointer(&cname))
		return fn
	}
	if err := d.load(lookup); err != nil {
		d.DestroyDevice()
		return nil, err
	}
	return d, nil
}

// DeviceFuncs holds a logical device and its entry points.
type DeviceFuncs struct {
	Handle Device

	destroyDevice                proc
	getDeviceQueue               proc
	deviceWaitIdle               proc
	queueSubmit                  proc
	queueWaitIdle                proc
	allocateMemory               proc
	freeMemory                   proc
	mapMemory                    proc
	unmapMemory                  proc
	flushMappedMemoryRanges      proc
	invalidateMappedMemoryRanges proc
	createBuffer                 proc
	destroyBuffer                proc
	getBufferMemoryRequirements  proc
	bindBufferMemory             proc
	createShaderModule           proc
	destroyShaderModule          proc
	createDescriptorSetLayout    proc
	destroyDescriptorSetLayout   proc
	createPipelineLayout         proc
	destroyPipelineLayout        proc
	createComputePipelines       proc
	destroyPipeline              proc
	createCommandPool            proc
	destroyCommandPool           proc
	allocateCommandBuffers       proc
	freeCommandBuffers           proc
	resetCommandBuffer           proc
	beginCommandBuffer           proc
	endCommandBuffer             proc
	cmdBindPipeline              proc
	cmdPushDescriptorSet         proc
	cmdDispatch                  proc
	cmdPipelineBarrier           proc
	cmdCopyBuffer                proc
	cmdFillBuffer                proc
	createSemaphore              proc
	destroySemaphore             proc
	waitSemaphores               proc
	getSemaphoreCounterValue     proc
}

func (d *DeviceFuncs) load(lookup func(string) unsafe.Pointer) error {
	specs := []procSpec{
		{&d.destroyDevice, "vkDestroyDevice", "v:hp", ""},
		{&d.getDeviceQueue, "vkGetDeviceQueue", "v:huup", ""},
		{&d.deviceWaitIdle, "vkDeviceWaitIdle", "i:h", ""},
		{&d.queueSubmit, "vkQueueSubmit", "i:huph", ""},
		{&d.queueWaitIdle, "vkQueueWaitIdle", "i:h", ""},
		{&d.allocateMemory, "vkAllocateMemory", "i:hppp", ""},
		{&d.freeMemory, "vkFreeMemory", "v:hhp", ""},
		{&d.mapMemory, "vkMapMemory", "i:hhUUup", ""},
		{&d.unmapMemory, "vkUnmapMemory", "v:hh", ""},
		{&d.flushMappedMemoryRanges, "vkFlushMappedMemoryRanges", "i:hup", ""},
		{&d.invalidateMappedMemoryRanges, "vkInvalidateMappedMemoryRanges", "i:hup", ""},
		{&d.createBuffer, "vkCreateBuffer", "i:hppp", ""},
		{&d.destroyBuffer, "vkDestroyBuffer", "v:hhp", ""},
		{&d.getBufferMemoryRequirements, "vkGetBufferMemoryRequirements", "v:hhp", ""},
		{&d.bindBufferMemory, "vkBindBufferMemory", "i:hhhU", ""},
		{&d.createShaderModule, "vkCreateShaderModule", "i:hppp", ""},
		{&d.destroyShaderModule, "vkDestroyShaderModule", "v:hhp", ""},
		{&d.createDescriptorSetLayout, "vkCreateDescriptorSetLayout", "i:hppp", ""},
		{&d.destroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout", "v:hhp", ""},
		{&d.createPipelineLayout, "vkCreatePipelineLayout", "i:hppp", ""},
		{&d.destroyPipelineLayout, "vkDestroyPipelineLayout", "v:hhp", ""},
		{&d.createComputePipelines, "vkCreateComputePipelines", "i:hhuppp", ""},
		{&d.destroyPipeline, "vkDestroyPipeline", "v:hhp", ""},
		{&d.createCommandPool, "vkCreateCommandPool", "i:hppp", ""},
		{&d.destroyCommandPool, "vkDestroyCommandPool", "v:hhp", ""},
		{&d.allocateCommandBuffers, "vkAllocateCommandBuffers", "i:hpp", ""},
		{&d.freeCommandBuffers, "vkFreeCommandBuffers", "v:hhup", ""},
		{&d.resetCommandBuffer, "vkResetCommandBuffer", "i:hu", ""},
		{&d.beginCommandBuffer, "vkBeginCommandBuffer", "i:hp", ""},
		{&d.endCommandBuffer, "vkEndCommandBuffer", "i:h", ""},
		{&d.cmdBindPipeline, "vkCmdBindPipeline", "v:huh", ""},
		// Core in Vulkan 1.4; the extension's name works with the extension
		// enabled.
		{&d.cmdPushDescriptorSet, "vkCmdPushDescriptorSetKHR", "v:huhuup", "vkCmdPushDescriptorSet"},
		{&d.cmdDispatch, "vkCmdDispatch", "v:huuu", ""},
		{&d.cmdPipelineBarrier, "vkCmdPipelineBarrier", "v:huuuupupup", ""},
		{&d.cmdCopyBuffer, "vkCmdCopyBuffer", "v:hhhup", ""},
		{&d.cmdFillBuffer, "vkCmdFillBuffer", "v:hhUUu", ""},
		{&d.createSemaphore, "vkCreateSemaphore", "i:hppp", ""},
		{&d.destroySemaphore, "vkDestroySemaphore", "v:hhp", ""},
		{&d.waitSemaphores, "vkWaitSemaphores", "i:hpU", "vkWaitSemaphoresKHR"},
		{&d.getSemaphoreCounterValue, "vkGetSemaphoreCounterValue", "i:hhp", "vkGetSemaphoreCounterValueKHR"},
	}
	if err := load(lookup, specs); err != nil {
		return err
	}
	if m := missing(specs); len(m) > 0 {
		return fmt.Errorf("the Vulkan device lacks %s", strings.Join(m, ", "))
	}
	return nil
}

// DestroyDevice destroys the device.
func (d *DeviceFuncs) DestroyDevice() {
	if d.destroyDevice.loaded() {
		d.destroyDevice.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&noAlloc))
	}
}

// GetDeviceQueue returns a queue of the device.
func (d *DeviceFuncs) GetDeviceQueue(family, index uint32) Queue {
	var q Queue
	pq := &q
	d.getDeviceQueue.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&family), unsafe.Pointer(&index), unsafe.Pointer(&pq))
	return q
}

// DeviceWaitIdle waits for the device to finish all its work.
func (d *DeviceFuncs) DeviceWaitIdle() error {
	var r Result
	d.deviceWaitIdle.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle))
	return r.Check("vkDeviceWaitIdle")
}

// QueueSubmit submits work to q.
func (d *DeviceFuncs) QueueSubmit(q Queue, submits []SubmitInfo, fence Fence) error {
	var r Result
	n := uint32(len(submits))
	var p *SubmitInfo
	if n > 0 {
		p = &submits[0]
	}
	d.queueSubmit.call(unsafe.Pointer(&r), unsafe.Pointer(&q), unsafe.Pointer(&n), unsafe.Pointer(&p), unsafe.Pointer(&fence))
	return r.Check("vkQueueSubmit")
}

// QueueWaitIdle waits for q to finish its work.
func (d *DeviceFuncs) QueueWaitIdle(q Queue) error {
	var r Result
	d.queueWaitIdle.call(unsafe.Pointer(&r), unsafe.Pointer(&q))
	return r.Check("vkQueueWaitIdle")
}

// AllocateMemory allocates device memory.
func (d *DeviceFuncs) AllocateMemory(info *MemoryAllocateInfo) (DeviceMemory, error) {
	var mem DeviceMemory
	var r Result
	pm := &mem
	d.allocateMemory.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pm))
	return mem, r.Check("vkAllocateMemory")
}

// FreeMemory frees device memory.
func (d *DeviceFuncs) FreeMemory(mem DeviceMemory) {
	d.freeMemory.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&mem), unsafe.Pointer(&noAlloc))
}

// MapMemory maps size bytes of mem from offset, returning their address.
func (d *DeviceFuncs) MapMemory(mem DeviceMemory, offset, size DeviceSize) (unsafe.Pointer, error) {
	var ptr unsafe.Pointer
	var r Result
	var flags Flags
	pp := &ptr
	d.mapMemory.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&mem), unsafe.Pointer(&offset), unsafe.Pointer(&size), unsafe.Pointer(&flags), unsafe.Pointer(&pp))
	return ptr, r.Check("vkMapMemory")
}

// UnmapMemory unmaps mem.
func (d *DeviceFuncs) UnmapMemory(mem DeviceMemory) {
	d.unmapMemory.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&mem))
}

// FlushMappedMemoryRanges makes host writes to non-coherent memory visible
// to the device.
func (d *DeviceFuncs) FlushMappedMemoryRanges(ranges []MappedMemoryRange) error {
	var r Result
	n := uint32(len(ranges))
	p := &ranges[0]
	d.flushMappedMemoryRanges.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&n), unsafe.Pointer(&p))
	return r.Check("vkFlushMappedMemoryRanges")
}

// InvalidateMappedMemoryRanges makes device writes to non-coherent memory
// visible to the host.
func (d *DeviceFuncs) InvalidateMappedMemoryRanges(ranges []MappedMemoryRange) error {
	var r Result
	n := uint32(len(ranges))
	p := &ranges[0]
	d.invalidateMappedMemoryRanges.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&n), unsafe.Pointer(&p))
	return r.Check("vkInvalidateMappedMemoryRanges")
}

// CreateBuffer creates a buffer.
func (d *DeviceFuncs) CreateBuffer(info *BufferCreateInfo) (Buffer, error) {
	var b Buffer
	var r Result
	pb := &b
	d.createBuffer.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pb))
	return b, r.Check("vkCreateBuffer")
}

// DestroyBuffer destroys a buffer.
func (d *DeviceFuncs) DestroyBuffer(b Buffer) {
	d.destroyBuffer.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&b), unsafe.Pointer(&noAlloc))
}

// GetBufferMemoryRequirements returns what memory b needs.
func (d *DeviceFuncs) GetBufferMemoryRequirements(b Buffer) MemoryRequirements {
	var req MemoryRequirements
	p := &req
	d.getBufferMemoryRequirements.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&b), unsafe.Pointer(&p))
	return req
}

// BindBufferMemory binds b to mem at offset.
func (d *DeviceFuncs) BindBufferMemory(b Buffer, mem DeviceMemory, offset DeviceSize) error {
	var r Result
	d.bindBufferMemory.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&b), unsafe.Pointer(&mem), unsafe.Pointer(&offset))
	return r.Check("vkBindBufferMemory")
}

// CreateShaderModule creates a shader module from SPIR-V words.
func (d *DeviceFuncs) CreateShaderModule(code []uint32) (ShaderModule, error) {
	info := &ShaderModuleCreateInfo{
		SType:    StructureTypeShaderModuleCreateInfo,
		CodeSize: uintptr(len(code)) * 4,
		PCode:    &code[0],
	}
	var m ShaderModule
	var r Result
	pm := &m
	d.createShaderModule.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pm))
	return m, r.Check("vkCreateShaderModule")
}

// DestroyShaderModule destroys a shader module.
func (d *DeviceFuncs) DestroyShaderModule(m ShaderModule) {
	d.destroyShaderModule.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&m), unsafe.Pointer(&noAlloc))
}

// CreateDescriptorSetLayout creates a descriptor set layout.
func (d *DeviceFuncs) CreateDescriptorSetLayout(info *DescriptorSetLayoutCreateInfo) (DescriptorSetLayout, error) {
	var l DescriptorSetLayout
	var r Result
	pl := &l
	d.createDescriptorSetLayout.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pl))
	return l, r.Check("vkCreateDescriptorSetLayout")
}

// DestroyDescriptorSetLayout destroys a descriptor set layout.
func (d *DeviceFuncs) DestroyDescriptorSetLayout(l DescriptorSetLayout) {
	d.destroyDescriptorSetLayout.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&l), unsafe.Pointer(&noAlloc))
}

// CreatePipelineLayout creates a pipeline layout.
func (d *DeviceFuncs) CreatePipelineLayout(info *PipelineLayoutCreateInfo) (PipelineLayout, error) {
	var l PipelineLayout
	var r Result
	pl := &l
	d.createPipelineLayout.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pl))
	return l, r.Check("vkCreatePipelineLayout")
}

// DestroyPipelineLayout destroys a pipeline layout.
func (d *DeviceFuncs) DestroyPipelineLayout(l PipelineLayout) {
	d.destroyPipelineLayout.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&l), unsafe.Pointer(&noAlloc))
}

// CreateComputePipeline creates one compute pipeline.
func (d *DeviceFuncs) CreateComputePipeline(cache PipelineCache, info *ComputePipelineCreateInfo) (Pipeline, error) {
	var p Pipeline
	var r Result
	n := uint32(1)
	pp := &p
	d.createComputePipelines.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&cache), unsafe.Pointer(&n), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pp))
	if err := r.Check("vkCreateComputePipelines"); err != nil {
		return 0, err
	}
	if p == 0 {
		return 0, &Error{Func: "vkCreateComputePipelines", Result: ErrorUnknown}
	}
	return p, nil
}

// DestroyPipeline destroys a pipeline.
func (d *DeviceFuncs) DestroyPipeline(p Pipeline) {
	d.destroyPipeline.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&p), unsafe.Pointer(&noAlloc))
}

// CreateCommandPool creates a command pool.
func (d *DeviceFuncs) CreateCommandPool(info *CommandPoolCreateInfo) (CommandPool, error) {
	var p CommandPool
	var r Result
	pp := &p
	d.createCommandPool.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&pp))
	return p, r.Check("vkCreateCommandPool")
}

// DestroyCommandPool destroys a command pool and its command buffers.
func (d *DeviceFuncs) DestroyCommandPool(p CommandPool) {
	d.destroyCommandPool.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&p), unsafe.Pointer(&noAlloc))
}

// AllocateCommandBuffer allocates a primary command buffer from pool.
func (d *DeviceFuncs) AllocateCommandBuffer(pool CommandPool) (CommandBuffer, error) {
	info := &CommandBufferAllocateInfo{
		SType:              StructureTypeCommandBufferAllocateInfo,
		CommandPool:        pool,
		Level:              CommandBufferLevelPrimary,
		CommandBufferCount: 1,
	}
	var cb CommandBuffer
	var r Result
	pcb := &cb
	d.allocateCommandBuffers.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&pcb))
	return cb, r.Check("vkAllocateCommandBuffers")
}

// ResetCommandBuffer resets cb, which must come from a pool created with
// CommandPoolCreateResetCommandBufferBit.
func (d *DeviceFuncs) ResetCommandBuffer(cb CommandBuffer) error {
	var r Result
	var flags Flags
	d.resetCommandBuffer.call(unsafe.Pointer(&r), unsafe.Pointer(&cb), unsafe.Pointer(&flags))
	return r.Check("vkResetCommandBuffer")
}

// BeginCommandBuffer begins recording cb, for one submission.
func (d *DeviceFuncs) BeginCommandBuffer(cb CommandBuffer) error {
	info := &CommandBufferBeginInfo{
		SType: StructureTypeCommandBufferBeginInfo,
		Flags: CommandBufferUsageOneTimeSubmitBit,
	}
	var r Result
	d.beginCommandBuffer.call(unsafe.Pointer(&r), unsafe.Pointer(&cb), unsafe.Pointer(&info))
	return r.Check("vkBeginCommandBuffer")
}

// EndCommandBuffer ends recording cb.
func (d *DeviceFuncs) EndCommandBuffer(cb CommandBuffer) error {
	var r Result
	d.endCommandBuffer.call(unsafe.Pointer(&r), unsafe.Pointer(&cb))
	return r.Check("vkEndCommandBuffer")
}

// CmdBindComputePipeline binds a compute pipeline.
func (d *DeviceFuncs) CmdBindComputePipeline(cb CommandBuffer, p Pipeline) {
	bp := PipelineBindPointCompute
	d.cmdBindPipeline.call(nil, unsafe.Pointer(&cb), unsafe.Pointer(&bp), unsafe.Pointer(&p))
}

// CmdPushDescriptorSet pushes descriptor set set of a compute pipeline
// layout.
func (d *DeviceFuncs) CmdPushDescriptorSet(cb CommandBuffer, layout PipelineLayout, set uint32, writes []WriteDescriptorSet) {
	bp := PipelineBindPointCompute
	n := uint32(len(writes))
	p := &writes[0]
	d.cmdPushDescriptorSet.call(nil, unsafe.Pointer(&cb), unsafe.Pointer(&bp), unsafe.Pointer(&layout), unsafe.Pointer(&set), unsafe.Pointer(&n), unsafe.Pointer(&p))
}

// CmdDispatch records a dispatch of x by y by z workgroups.
func (d *DeviceFuncs) CmdDispatch(cb CommandBuffer, x, y, z uint32) {
	d.cmdDispatch.call(nil, unsafe.Pointer(&cb), unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&z))
}

// CmdMemoryBarrier records a pipeline barrier with one global memory
// barrier.
func (d *DeviceFuncs) CmdMemoryBarrier(cb CommandBuffer, srcStages, dstStages Flags, barrier *MemoryBarrier) {
	var deps Flags
	n := uint32(1)
	var zero uint32
	var none unsafe.Pointer
	d.cmdPipelineBarrier.call(nil, unsafe.Pointer(&cb), unsafe.Pointer(&srcStages), unsafe.Pointer(&dstStages), unsafe.Pointer(&deps),
		unsafe.Pointer(&n), unsafe.Pointer(&barrier),
		unsafe.Pointer(&zero), unsafe.Pointer(&none),
		unsafe.Pointer(&zero), unsafe.Pointer(&none))
}

// CmdCopyBuffer records copies from src to dst.
func (d *DeviceFuncs) CmdCopyBuffer(cb CommandBuffer, src, dst Buffer, regions []BufferCopy) {
	n := uint32(len(regions))
	p := &regions[0]
	d.cmdCopyBuffer.call(nil, unsafe.Pointer(&cb), unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&n), unsafe.Pointer(&p))
}

// CmdFillBuffer records a fill of size bytes of dst from offset with the
// word data.
func (d *DeviceFuncs) CmdFillBuffer(cb CommandBuffer, dst Buffer, offset, size DeviceSize, data uint32) {
	d.cmdFillBuffer.call(nil, unsafe.Pointer(&cb), unsafe.Pointer(&dst), unsafe.Pointer(&offset), unsafe.Pointer(&size), unsafe.Pointer(&data))
}

// CreateTimelineSemaphore creates a timeline semaphore starting at initial.
func (d *DeviceFuncs) CreateTimelineSemaphore(initial uint64) (Semaphore, error) {
	typ := &SemaphoreTypeCreateInfo{
		SType:         StructureTypeSemaphoreTypeCreateInfo,
		SemaphoreType: SemaphoreTypeTimeline,
		InitialValue:  initial,
	}
	info := &SemaphoreCreateInfo{
		SType: StructureTypeSemaphoreCreateInfo,
		PNext: unsafe.Pointer(typ),
	}
	var s Semaphore
	var r Result
	ps := &s
	d.createSemaphore.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&noAlloc), unsafe.Pointer(&ps))
	return s, r.Check("vkCreateSemaphore")
}

// DestroySemaphore destroys a semaphore.
func (d *DeviceFuncs) DestroySemaphore(s Semaphore) {
	d.destroySemaphore.call(nil, unsafe.Pointer(&d.Handle), unsafe.Pointer(&s), unsafe.Pointer(&noAlloc))
}

// WaitSemaphore waits up to timeout nanoseconds for timeline semaphore s to
// reach value.  It returns Timeout if it doesn't.
func (d *DeviceFuncs) WaitSemaphore(s Semaphore, value uint64, timeout uint64) Result {
	info := &SemaphoreWaitInfo{
		SType:          StructureTypeSemaphoreWaitInfo,
		SemaphoreCount: 1,
		PSemaphores:    &s,
		PValues:        &value,
	}
	var r Result
	d.waitSemaphores.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&info), unsafe.Pointer(&timeout))
	return r
}

// GetSemaphoreCounterValue returns timeline semaphore s's current value.
func (d *DeviceFuncs) GetSemaphoreCounterValue(s Semaphore) (uint64, error) {
	var v uint64
	var r Result
	pv := &v
	d.getSemaphoreCounterValue.call(unsafe.Pointer(&r), unsafe.Pointer(&d.Handle), unsafe.Pointer(&s), unsafe.Pointer(&pv))
	return v, r.Check("vkGetSemaphoreCounterValue")
}
