//go:build amd64 || arm64

package vk

import (
	"testing"
	"unsafe"
)

// The struct layouts must match C's.  These sizes are from the Vulkan
// headers, on 64-bit platforms.
func TestStructSizes(t *testing.T) {
	for _, c := range []struct {
		name string
		got  uintptr
		want uintptr
	}{
		{"VkPhysicalDeviceLimits", unsafe.Sizeof(PhysicalDeviceLimits{}), 504},
		{"VkPhysicalDeviceProperties", unsafe.Sizeof(PhysicalDeviceProperties{}), 824},
		{"VkPhysicalDeviceFeatures", unsafe.Sizeof(PhysicalDeviceFeatures{}), 220},
		{"VkPhysicalDeviceMemoryProperties", unsafe.Sizeof(PhysicalDeviceMemoryProperties{}), 520},
		{"VkPhysicalDeviceVulkan12Features", unsafe.Sizeof(PhysicalDeviceVulkan12Features{}), 208},
		{"VkPhysicalDeviceVulkan13Features", unsafe.Sizeof(PhysicalDeviceVulkan13Features{}), 80},
		{"VkComputePipelineCreateInfo", unsafe.Sizeof(ComputePipelineCreateInfo{}), 96},
		{"VkWriteDescriptorSet", unsafe.Sizeof(WriteDescriptorSet{}), 64},
		{"VkCooperativeMatrixPropertiesKHR", unsafe.Sizeof(CooperativeMatrixProperties{}), 56},
		{"VkSubmitInfo", unsafe.Sizeof(SubmitInfo{}), 72},
		{"VkBufferCreateInfo", unsafe.Sizeof(BufferCreateInfo{}), 56},
		{"VkDeviceCreateInfo", unsafe.Sizeof(DeviceCreateInfo{}), 72},
	} {
		if c.got != c.want {
			t.Errorf("%s is %d bytes, want %d", c.name, c.got, c.want)
		}
	}
}

func TestEnumerate(t *testing.T) {
	g, err := LoadGlobal()
	if err != nil {
		t.Skipf("No Vulkan: %v", err)
	}
	v := g.EnumerateInstanceVersion()
	t.Logf("Instance version %d.%d", APIVersionMajor(v), APIVersionMinor(v))
	app := &ApplicationInfo{SType: StructureTypeApplicationInfo, APIVersion: MakeAPIVersion(1, 3, 0)}
	inst, err := g.CreateInstance(&InstanceCreateInfo{SType: StructureTypeInstanceCreateInfo, PApplicationInfo: app})
	if err != nil {
		t.Fatalf("CreateInstance: %v", err)
	}
	defer inst.DestroyInstance()
	pds, err := inst.EnumeratePhysicalDevices()
	if err != nil {
		t.Fatalf("EnumeratePhysicalDevices: %v", err)
	}
	for _, pd := range pds {
		props := &PhysicalDeviceProperties2{SType: StructureTypePhysicalDeviceProperties2}
		inst.GetPhysicalDeviceProperties2(pd, props)
		p := &props.Properties
		t.Logf("%s: Vulkan %d.%d, vendor %#x, max storage buffer range %d, max workgroups %v, min uniform offset alignment %d",
			GoString(p.DeviceName[:]), APIVersionMajor(p.APIVersion), APIVersionMinor(p.APIVersion), p.VendorID,
			p.Limits.MaxStorageBufferRange, p.Limits.MaxComputeWorkGroupCount, p.Limits.MinUniformBufferOffsetAlignment)
		coop, err := inst.GetPhysicalDeviceCooperativeMatrixProperties(pd)
		if err != nil {
			t.Errorf("GetPhysicalDeviceCooperativeMatrixProperties: %v", err)
		}
		for _, c := range coop {
			t.Logf("  coopmat %dx%dx%d A=%d B=%d C=%d R=%d", c.MSize, c.NSize, c.KSize, c.AType, c.BType, c.CType, c.ResultType)
		}
	}
}
