//go:build amd64 || arm64

package vk

import "unsafe"

// Handles.  Dispatchable handles (Instance, PhysicalDevice, Device, Queue,
// CommandBuffer) are pointers, and the rest are 64-bit integers; on the 64-bit
// platforms this package supports, both are 8 bytes, passed the same way.
type (
	Instance       uintptr
	PhysicalDevice uintptr
	Device         uintptr
	Queue          uintptr
	CommandBuffer  uintptr

	DeviceMemory        uint64
	Buffer              uint64
	ShaderModule        uint64
	DescriptorSetLayout uint64
	PipelineLayout      uint64
	Pipeline            uint64
	PipelineCache       uint64
	CommandPool         uint64
	Semaphore           uint64
	Fence               uint64
)

type (
	Bool32        uint32
	DeviceSize    uint64
	Flags         uint32
	StructureType uint32
)

// Result is a VkResult.
type Result int32

// Results.
const (
	Success                   Result = 0
	NotReady                  Result = 1
	Timeout                   Result = 2
	Incomplete                Result = 5
	ErrorOutOfHostMemory      Result = -1
	ErrorOutOfDeviceMemory    Result = -2
	ErrorInitializationFailed Result = -3
	ErrorDeviceLost           Result = -4
	ErrorMemoryMapFailed      Result = -5
	ErrorLayerNotPresent      Result = -6
	ErrorExtensionNotPresent  Result = -7
	ErrorFeatureNotPresent    Result = -8
	ErrorIncompatibleDriver   Result = -9
	ErrorTooManyObjects       Result = -10
	ErrorUnknown              Result = -13
)

var resultNames = map[Result]string{
	Success:                   "VK_SUCCESS",
	NotReady:                  "VK_NOT_READY",
	Timeout:                   "VK_TIMEOUT",
	Incomplete:                "VK_INCOMPLETE",
	ErrorOutOfHostMemory:      "VK_ERROR_OUT_OF_HOST_MEMORY",
	ErrorOutOfDeviceMemory:    "VK_ERROR_OUT_OF_DEVICE_MEMORY",
	ErrorInitializationFailed: "VK_ERROR_INITIALIZATION_FAILED",
	ErrorDeviceLost:           "VK_ERROR_DEVICE_LOST",
	ErrorMemoryMapFailed:      "VK_ERROR_MEMORY_MAP_FAILED",
	ErrorLayerNotPresent:      "VK_ERROR_LAYER_NOT_PRESENT",
	ErrorExtensionNotPresent:  "VK_ERROR_EXTENSION_NOT_PRESENT",
	ErrorFeatureNotPresent:    "VK_ERROR_FEATURE_NOT_PRESENT",
	ErrorIncompatibleDriver:   "VK_ERROR_INCOMPATIBLE_DRIVER",
	ErrorTooManyObjects:       "VK_ERROR_TOO_MANY_OBJECTS",
	ErrorUnknown:              "VK_ERROR_UNKNOWN",
}

func (r Result) String() string {
	if s, ok := resultNames[r]; ok {
		return s
	}
	return "VkResult(" + itoa(int(r)) + ")"
}

// Error is a failing Result, as an error.
type Error struct {
	Func   string
	Result Result
}

func (e *Error) Error() string { return e.Func + ": " + e.Result.String() }

// Check returns nil if r is a success code, or else an *Error naming fn.
func (r Result) Check(fn string) error {
	if r >= 0 {
		return nil
	}
	return &Error{Func: fn, Result: r}
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	neg := i < 0
	if neg {
		i = -i
	}
	var b [20]byte
	n := len(b)
	for i > 0 {
		n--
		b[n] = byte('0' + i%10)
		i /= 10
	}
	if neg {
		n--
		b[n] = '-'
	}
	return string(b[n:])
}

// True and False are VkBool32's values.
const (
	True  Bool32 = 1
	False Bool32 = 0
)

// WholeSize is VK_WHOLE_SIZE.
const WholeSize DeviceSize = ^DeviceSize(0)

// MakeAPIVersion is VK_MAKE_API_VERSION, with variant 0.
func MakeAPIVersion(major, minor, patch uint32) uint32 {
	return major<<22 | minor<<12 | patch
}

// APIVersionMajor and APIVersionMinor take apart a version from
// MakeAPIVersion.
func APIVersionMajor(v uint32) uint32 { return (v >> 22) & 0x7f }
func APIVersionMinor(v uint32) uint32 { return (v >> 12) & 0x3ff }

// Structure types.
const (
	StructureTypeApplicationInfo                                   StructureType = 0
	StructureTypeInstanceCreateInfo                                StructureType = 1
	StructureTypeDeviceQueueCreateInfo                             StructureType = 2
	StructureTypeDeviceCreateInfo                                  StructureType = 3
	StructureTypeSubmitInfo                                        StructureType = 4
	StructureTypeMemoryAllocateInfo                                StructureType = 5
	StructureTypeMappedMemoryRange                                 StructureType = 6
	StructureTypeSemaphoreCreateInfo                               StructureType = 9
	StructureTypeBufferCreateInfo                                  StructureType = 12
	StructureTypeShaderModuleCreateInfo                            StructureType = 16
	StructureTypePipelineShaderStageCreateInfo                     StructureType = 18
	StructureTypeComputePipelineCreateInfo                         StructureType = 29
	StructureTypePipelineLayoutCreateInfo                          StructureType = 30
	StructureTypeDescriptorSetLayoutCreateInfo                     StructureType = 32
	StructureTypeWriteDescriptorSet                                StructureType = 35
	StructureTypeCommandPoolCreateInfo                             StructureType = 39
	StructureTypeCommandBufferAllocateInfo                         StructureType = 40
	StructureTypeCommandBufferBeginInfo                            StructureType = 42
	StructureTypeMemoryBarrier                                     StructureType = 46
	StructureTypePhysicalDeviceVulkan11Features                    StructureType = 49
	StructureTypePhysicalDeviceVulkan11Properties                  StructureType = 50
	StructureTypePhysicalDeviceVulkan12Features                    StructureType = 51
	StructureTypePhysicalDeviceVulkan12Properties                  StructureType = 52
	StructureTypePhysicalDeviceVulkan13Features                    StructureType = 53
	StructureTypePhysicalDeviceVulkan13Properties                  StructureType = 54
	StructureTypePhysicalDeviceFeatures2                           StructureType = 1000059000
	StructureTypePhysicalDeviceProperties2                         StructureType = 1000059001
	StructureTypePhysicalDeviceMemoryProperties2                   StructureType = 1000059006
	StructureTypePhysicalDeviceSubgroupProperties                  StructureType = 1000094000
	StructureTypeMemoryDedicatedAllocateInfo                       StructureType = 1000127001
	StructureTypePhysicalDeviceShaderBfloat16Features              StructureType = 1000141000
	StructureTypePhysicalDeviceMaintenance3Properties              StructureType = 1000168000
	StructureTypeSemaphoreTypeCreateInfo                           StructureType = 1000207002
	StructureTypeTimelineSemaphoreSubmitInfo                       StructureType = 1000207003
	StructureTypeSemaphoreWaitInfo                                 StructureType = 1000207004
	StructureTypePhysicalDeviceSubgroupSizeControlProperties       StructureType = 1000225000
	StructureTypePipelineShaderStageRequiredSubgroupSizeCreateInfo StructureType = 1000225001
	StructureTypePhysicalDeviceMemoryBudgetProperties              StructureType = 1000237000
	StructureTypePhysicalDeviceMaintenance4Properties              StructureType = 1000413001
	StructureTypePhysicalDeviceCooperativeMatrixFeatures           StructureType = 1000506000
	StructureTypeCooperativeMatrixProperties                       StructureType = 1000506001
	StructureTypePhysicalDeviceShaderFloat8Features                StructureType = 1000567000
)

// Physical device types.
const (
	PhysicalDeviceTypeOther         uint32 = 0
	PhysicalDeviceTypeIntegratedGPU uint32 = 1
	PhysicalDeviceTypeDiscreteGPU   uint32 = 2
	PhysicalDeviceTypeVirtualGPU    uint32 = 3
	PhysicalDeviceTypeCPU           uint32 = 4
)

// Queue flags.
const (
	QueueGraphicsBit Flags = 0x1
	QueueComputeBit  Flags = 0x2
	QueueTransferBit Flags = 0x4
)

// Memory property and heap flags.
const (
	MemoryPropertyDeviceLocalBit  Flags = 0x1
	MemoryPropertyHostVisibleBit  Flags = 0x2
	MemoryPropertyHostCoherentBit Flags = 0x4
	MemoryPropertyHostCachedBit   Flags = 0x8

	MemoryHeapDeviceLocalBit Flags = 0x1
)

// Buffer usage flags.
const (
	BufferUsageTransferSrcBit   Flags = 0x1
	BufferUsageTransferDstBit   Flags = 0x2
	BufferUsageUniformBufferBit Flags = 0x10
	BufferUsageStorageBufferBit Flags = 0x20
)

// SharingModeExclusive is VK_SHARING_MODE_EXCLUSIVE.
const SharingModeExclusive uint32 = 0

// Descriptor types.
const (
	DescriptorTypeUniformBuffer uint32 = 6
	DescriptorTypeStorageBuffer uint32 = 7
)

// Shader stages, and pipeline bind points.
const (
	ShaderStageComputeBit                      Flags  = 0x20
	PipelineBindPointCompute                   uint32 = 1
	DescriptorSetLayoutCreatePushDescriptorBit Flags  = 0x1

	PipelineShaderStageCreateAllowVaryingSubgroupSizeBit Flags = 0x1
	PipelineShaderStageCreateRequireFullSubgroupsBit     Flags = 0x2
)

// Command pool and buffer flags.
const (
	CommandPoolCreateTransientBit          Flags  = 0x1
	CommandPoolCreateResetCommandBufferBit Flags  = 0x2
	CommandBufferLevelPrimary              uint32 = 0
	CommandBufferUsageOneTimeSubmitBit     Flags  = 0x1
)

// Pipeline stages and access flags.
const (
	PipelineStageTopOfPipeBit     Flags = 0x1
	PipelineStageComputeShaderBit Flags = 0x800
	PipelineStageTransferBit      Flags = 0x1000
	PipelineStageBottomOfPipeBit  Flags = 0x2000
	PipelineStageHostBit          Flags = 0x4000
	PipelineStageAllCommandsBit   Flags = 0x10000

	AccessUniformReadBit   Flags = 0x8
	AccessShaderReadBit    Flags = 0x20
	AccessShaderWriteBit   Flags = 0x40
	AccessTransferReadBit  Flags = 0x800
	AccessTransferWriteBit Flags = 0x1000
	AccessHostReadBit      Flags = 0x2000
	AccessHostWriteBit     Flags = 0x4000
	AccessMemoryReadBit    Flags = 0x8000
	AccessMemoryWriteBit   Flags = 0x10000
)

// Semaphore types.
const (
	SemaphoreTypeBinary   uint32 = 0
	SemaphoreTypeTimeline uint32 = 1
)

// Subgroup feature flags.
const (
	SubgroupFeatureBasicBit Flags = 0x1
)

// ComponentType is a VkComponentTypeKHR, the type of a cooperative matrix's
// elements.
type ComponentType uint32

// Component types.
const (
	ComponentTypeFloat16    ComponentType = 0
	ComponentTypeFloat32    ComponentType = 1
	ComponentTypeFloat64    ComponentType = 2
	ComponentTypeSint8      ComponentType = 3
	ComponentTypeSint16     ComponentType = 4
	ComponentTypeSint32     ComponentType = 5
	ComponentTypeSint64     ComponentType = 6
	ComponentTypeUint8      ComponentType = 7
	ComponentTypeUint16     ComponentType = 8
	ComponentTypeUint32     ComponentType = 9
	ComponentTypeUint64     ComponentType = 10
	ComponentTypeBfloat16   ComponentType = 1000141000
	ComponentTypeFloat8E4M3 ComponentType = 1000491002
	ComponentTypeFloat8E5M2 ComponentType = 1000491003
)

// ScopeSubgroup is VK_SCOPE_SUBGROUP_KHR.
const ScopeSubgroup uint32 = 3

// Extension and layer names.
const (
	KHRPushDescriptorExtensionName    = "VK_KHR_push_descriptor"
	KHRCooperativeMatrixExtensionName = "VK_KHR_cooperative_matrix"
	KHRShaderBfloat16ExtensionName    = "VK_KHR_shader_bfloat16"
	EXTShaderFloat8ExtensionName      = "VK_EXT_shader_float8"
	EXTMemoryBudgetExtensionName      = "VK_EXT_memory_budget"

	// KHRPortabilityEnumerationExtensionName is the instance extension that
	// lists portability drivers, such as MoltenVK, which implement Vulkan on
	// top of another API and so don't implement all of it.  A device from
	// such a driver has KHRPortabilitySubsetExtensionName, which must be
	// enabled.
	KHRPortabilityEnumerationExtensionName = "VK_KHR_portability_enumeration"
	KHRPortabilitySubsetExtensionName      = "VK_KHR_portability_subset"

	// InstanceCreateEnumeratePortabilityBitKHR is the InstanceCreateInfo
	// flag that lists portability drivers.
	InstanceCreateEnumeratePortabilityBitKHR Flags = 0x00000001
	KhronosValidationLayerName                     = "VK_LAYER_KHRONOS_validation"
)

// MaxMemoryTypes and MaxMemoryHeaps are VK_MAX_MEMORY_TYPES and
// VK_MAX_MEMORY_HEAPS.
const (
	MaxMemoryTypes = 32
	MaxMemoryHeaps = 16
)

// Structures.  Their layouts are C's: Go lays out these field types the same
// way on 64-bit platforms.  PNext fields chain extension structures, which
// must stay reachable (they are, from the structure that points to them)
// for as long as a call uses them.

type ApplicationInfo struct {
	SType              StructureType
	PNext              unsafe.Pointer
	PApplicationName   *byte
	ApplicationVersion uint32
	PEngineName        *byte
	EngineVersion      uint32
	APIVersion         uint32
}

type InstanceCreateInfo struct {
	SType                   StructureType
	PNext                   unsafe.Pointer
	Flags                   Flags
	PApplicationInfo        *ApplicationInfo
	EnabledLayerCount       uint32
	PPEnabledLayerNames     **byte
	EnabledExtensionCount   uint32
	PPEnabledExtensionNames **byte
}

type ExtensionProperties struct {
	ExtensionName [256]byte
	SpecVersion   uint32
}

type LayerProperties struct {
	LayerName             [256]byte
	SpecVersion           uint32
	ImplementationVersion uint32
	Description           [256]byte
}

type PhysicalDeviceLimits struct {
	MaxImageDimension1D                             uint32
	MaxImageDimension2D                             uint32
	MaxImageDimension3D                             uint32
	MaxImageDimensionCube                           uint32
	MaxImageArrayLayers                             uint32
	MaxTexelBufferElements                          uint32
	MaxUniformBufferRange                           uint32
	MaxStorageBufferRange                           uint32
	MaxPushConstantsSize                            uint32
	MaxMemoryAllocationCount                        uint32
	MaxSamplerAllocationCount                       uint32
	BufferImageGranularity                          DeviceSize
	SparseAddressSpaceSize                          DeviceSize
	MaxBoundDescriptorSets                          uint32
	MaxPerStageDescriptorSamplers                   uint32
	MaxPerStageDescriptorUniformBuffers             uint32
	MaxPerStageDescriptorStorageBuffers             uint32
	MaxPerStageDescriptorSampledImages              uint32
	MaxPerStageDescriptorStorageImages              uint32
	MaxPerStageDescriptorInputAttachments           uint32
	MaxPerStageResources                            uint32
	MaxDescriptorSetSamplers                        uint32
	MaxDescriptorSetUniformBuffers                  uint32
	MaxDescriptorSetUniformBuffersDynamic           uint32
	MaxDescriptorSetStorageBuffers                  uint32
	MaxDescriptorSetStorageBuffersDynamic           uint32
	MaxDescriptorSetSampledImages                   uint32
	MaxDescriptorSetStorageImages                   uint32
	MaxDescriptorSetInputAttachments                uint32
	MaxVertexInputAttributes                        uint32
	MaxVertexInputBindings                          uint32
	MaxVertexInputAttributeOffset                   uint32
	MaxVertexInputBindingStride                     uint32
	MaxVertexOutputComponents                       uint32
	MaxTessellationGenerationLevel                  uint32
	MaxTessellationPatchSize                        uint32
	MaxTessellationControlPerVertexInputComponents  uint32
	MaxTessellationControlPerVertexOutputComponents uint32
	MaxTessellationControlPerPatchOutputComponents  uint32
	MaxTessellationControlTotalOutputComponents     uint32
	MaxTessellationEvaluationInputComponents        uint32
	MaxTessellationEvaluationOutputComponents       uint32
	MaxGeometryShaderInvocations                    uint32
	MaxGeometryInputComponents                      uint32
	MaxGeometryOutputComponents                     uint32
	MaxGeometryOutputVertices                       uint32
	MaxGeometryTotalOutputComponents                uint32
	MaxFragmentInputComponents                      uint32
	MaxFragmentOutputAttachments                    uint32
	MaxFragmentDualSrcAttachments                   uint32
	MaxFragmentCombinedOutputResources              uint32
	MaxComputeSharedMemorySize                      uint32
	MaxComputeWorkGroupCount                        [3]uint32
	MaxComputeWorkGroupInvocations                  uint32
	MaxComputeWorkGroupSize                         [3]uint32
	SubPixelPrecisionBits                           uint32
	SubTexelPrecisionBits                           uint32
	MipmapPrecisionBits                             uint32
	MaxDrawIndexedIndexValue                        uint32
	MaxDrawIndirectCount                            uint32
	MaxSamplerLodBias                               float32
	MaxSamplerAnisotropy                            float32
	MaxViewports                                    uint32
	MaxViewportDimensions                           [2]uint32
	ViewportBoundsRange                             [2]float32
	ViewportSubPixelBits                            uint32
	MinMemoryMapAlignment                           uintptr
	MinTexelBufferOffsetAlignment                   DeviceSize
	MinUniformBufferOffsetAlignment                 DeviceSize
	MinStorageBufferOffsetAlignment                 DeviceSize
	MinTexelOffset                                  int32
	MaxTexelOffset                                  uint32
	MinTexelGatherOffset                            int32
	MaxTexelGatherOffset                            uint32
	MinInterpolationOffset                          float32
	MaxInterpolationOffset                          float32
	SubPixelInterpolationOffsetBits                 uint32
	MaxFramebufferWidth                             uint32
	MaxFramebufferHeight                            uint32
	MaxFramebufferLayers                            uint32
	FramebufferColorSampleCounts                    Flags
	FramebufferDepthSampleCounts                    Flags
	FramebufferStencilSampleCounts                  Flags
	FramebufferNoAttachmentsSampleCounts            Flags
	MaxColorAttachments                             uint32
	SampledImageColorSampleCounts                   Flags
	SampledImageIntegerSampleCounts                 Flags
	SampledImageDepthSampleCounts                   Flags
	SampledImageStencilSampleCounts                 Flags
	StorageImageSampleCounts                        Flags
	MaxSampleMaskWords                              uint32
	TimestampComputeAndGraphics                     Bool32
	TimestampPeriod                                 float32
	MaxClipDistances                                uint32
	MaxCullDistances                                uint32
	MaxCombinedClipAndCullDistances                 uint32
	DiscreteQueuePriorities                         uint32
	PointSizeRange                                  [2]float32
	LineWidthRange                                  [2]float32
	PointSizeGranularity                            float32
	LineWidthGranularity                            float32
	StrictLines                                     Bool32
	StandardSampleLocations                         Bool32
	OptimalBufferCopyOffsetAlignment                DeviceSize
	OptimalBufferCopyRowPitchAlignment              DeviceSize
	NonCoherentAtomSize                             DeviceSize
}

type PhysicalDeviceSparseProperties struct {
	ResidencyStandard2DBlockShape            Bool32
	ResidencyStandard2DMultisampleBlockShape Bool32
	ResidencyStandard3DBlockShape            Bool32
	ResidencyAlignedMipSize                  Bool32
	ResidencyNonResidentStrict               Bool32
}

type PhysicalDeviceProperties struct {
	APIVersion        uint32
	DriverVersion     uint32
	VendorID          uint32
	DeviceID          uint32
	DeviceType        uint32
	DeviceName        [256]byte
	PipelineCacheUUID [16]byte
	Limits            PhysicalDeviceLimits
	SparseProperties  PhysicalDeviceSparseProperties
}

type PhysicalDeviceProperties2 struct {
	SType      StructureType
	PNext      unsafe.Pointer
	Properties PhysicalDeviceProperties
}

type PhysicalDeviceSubgroupProperties struct {
	SType                     StructureType
	PNext                     unsafe.Pointer
	SubgroupSize              uint32
	SupportedStages           Flags
	SupportedOperations       Flags
	QuadOperationsInAllStages Bool32
}

type PhysicalDeviceSubgroupSizeControlProperties struct {
	SType                        StructureType
	PNext                        unsafe.Pointer
	MinSubgroupSize              uint32
	MaxSubgroupSize              uint32
	MaxComputeWorkgroupSubgroups uint32
	RequiredSubgroupSizeStages   Flags
}

type PhysicalDeviceMaintenance3Properties struct {
	SType                   StructureType
	PNext                   unsafe.Pointer
	MaxPerSetDescriptors    uint32
	MaxMemoryAllocationSize DeviceSize
}

type PhysicalDeviceMaintenance4Properties struct {
	SType         StructureType
	PNext         unsafe.Pointer
	MaxBufferSize DeviceSize
}

type PhysicalDeviceFeatures struct {
	RobustBufferAccess                      Bool32
	FullDrawIndexUint32                     Bool32
	ImageCubeArray                          Bool32
	IndependentBlend                        Bool32
	GeometryShader                          Bool32
	TessellationShader                      Bool32
	SampleRateShading                       Bool32
	DualSrcBlend                            Bool32
	LogicOp                                 Bool32
	MultiDrawIndirect                       Bool32
	DrawIndirectFirstInstance               Bool32
	DepthClamp                              Bool32
	DepthBiasClamp                          Bool32
	FillModeNonSolid                        Bool32
	DepthBounds                             Bool32
	WideLines                               Bool32
	LargePoints                             Bool32
	AlphaToOne                              Bool32
	MultiViewport                           Bool32
	SamplerAnisotropy                       Bool32
	TextureCompressionETC2                  Bool32
	TextureCompressionASTC_LDR              Bool32
	TextureCompressionBC                    Bool32
	OcclusionQueryPrecise                   Bool32
	PipelineStatisticsQuery                 Bool32
	VertexPipelineStoresAndAtomics          Bool32
	FragmentStoresAndAtomics                Bool32
	ShaderTessellationAndGeometryPointSize  Bool32
	ShaderImageGatherExtended               Bool32
	ShaderStorageImageExtendedFormats       Bool32
	ShaderStorageImageMultisample           Bool32
	ShaderStorageImageReadWithoutFormat     Bool32
	ShaderStorageImageWriteWithoutFormat    Bool32
	ShaderUniformBufferArrayDynamicIndexing Bool32
	ShaderSampledImageArrayDynamicIndexing  Bool32
	ShaderStorageBufferArrayDynamicIndexing Bool32
	ShaderStorageImageArrayDynamicIndexing  Bool32
	ShaderClipDistance                      Bool32
	ShaderCullDistance                      Bool32
	ShaderFloat64                           Bool32
	ShaderInt64                             Bool32
	ShaderInt16                             Bool32
	ShaderResourceResidency                 Bool32
	ShaderResourceMinLod                    Bool32
	SparseBinding                           Bool32
	SparseResidencyBuffer                   Bool32
	SparseResidencyImage2D                  Bool32
	SparseResidencyImage3D                  Bool32
	SparseResidency2Samples                 Bool32
	SparseResidency4Samples                 Bool32
	SparseResidency8Samples                 Bool32
	SparseResidency16Samples                Bool32
	SparseResidencyAliased                  Bool32
	VariableMultisampleRate                 Bool32
	InheritedQueries                        Bool32
}

type PhysicalDeviceFeatures2 struct {
	SType    StructureType
	PNext    unsafe.Pointer
	Features PhysicalDeviceFeatures
}

type PhysicalDeviceVulkan11Features struct {
	SType                              StructureType
	PNext                              unsafe.Pointer
	StorageBuffer16BitAccess           Bool32
	UniformAndStorageBuffer16BitAccess Bool32
	StoragePushConstant16              Bool32
	StorageInputOutput16               Bool32
	Multiview                          Bool32
	MultiviewGeometryShader            Bool32
	MultiviewTessellationShader        Bool32
	VariablePointersStorageBuffer      Bool32
	VariablePointers                   Bool32
	ProtectedMemory                    Bool32
	SamplerYcbcrConversion             Bool32
	ShaderDrawParameters               Bool32
}

type PhysicalDeviceVulkan12Features struct {
	SType                                              StructureType
	PNext                                              unsafe.Pointer
	SamplerMirrorClampToEdge                           Bool32
	DrawIndirectCount                                  Bool32
	StorageBuffer8BitAccess                            Bool32
	UniformAndStorageBuffer8BitAccess                  Bool32
	StoragePushConstant8                               Bool32
	ShaderBufferInt64Atomics                           Bool32
	ShaderSharedInt64Atomics                           Bool32
	ShaderFloat16                                      Bool32
	ShaderInt8                                         Bool32
	DescriptorIndexing                                 Bool32
	ShaderInputAttachmentArrayDynamicIndexing          Bool32
	ShaderUniformTexelBufferArrayDynamicIndexing       Bool32
	ShaderStorageTexelBufferArrayDynamicIndexing       Bool32
	ShaderUniformBufferArrayNonUniformIndexing         Bool32
	ShaderSampledImageArrayNonUniformIndexing          Bool32
	ShaderStorageBufferArrayNonUniformIndexing         Bool32
	ShaderStorageImageArrayNonUniformIndexing          Bool32
	ShaderInputAttachmentArrayNonUniformIndexing       Bool32
	ShaderUniformTexelBufferArrayNonUniformIndexing    Bool32
	ShaderStorageTexelBufferArrayNonUniformIndexing    Bool32
	DescriptorBindingUniformBufferUpdateAfterBind      Bool32
	DescriptorBindingSampledImageUpdateAfterBind       Bool32
	DescriptorBindingStorageImageUpdateAfterBind       Bool32
	DescriptorBindingStorageBufferUpdateAfterBind      Bool32
	DescriptorBindingUniformTexelBufferUpdateAfterBind Bool32
	DescriptorBindingStorageTexelBufferUpdateAfterBind Bool32
	DescriptorBindingUpdateUnusedWhilePending          Bool32
	DescriptorBindingPartiallyBound                    Bool32
	DescriptorBindingVariableDescriptorCount           Bool32
	RuntimeDescriptorArray                             Bool32
	SamplerFilterMinmax                                Bool32
	ScalarBlockLayout                                  Bool32
	ImagelessFramebuffer                               Bool32
	UniformBufferStandardLayout                        Bool32
	ShaderSubgroupExtendedTypes                        Bool32
	SeparateDepthStencilLayouts                        Bool32
	HostQueryReset                                     Bool32
	TimelineSemaphore                                  Bool32
	BufferDeviceAddress                                Bool32
	BufferDeviceAddressCaptureReplay                   Bool32
	BufferDeviceAddressMultiDevice                     Bool32
	VulkanMemoryModel                                  Bool32
	VulkanMemoryModelDeviceScope                       Bool32
	VulkanMemoryModelAvailabilityVisibilityChains      Bool32
	ShaderOutputViewportIndex                          Bool32
	ShaderOutputLayer                                  Bool32
	SubgroupBroadcastDynamicId                         Bool32
}

type PhysicalDeviceVulkan13Features struct {
	SType                                              StructureType
	PNext                                              unsafe.Pointer
	RobustImageAccess                                  Bool32
	InlineUniformBlock                                 Bool32
	DescriptorBindingInlineUniformBlockUpdateAfterBind Bool32
	PipelineCreationCacheControl                       Bool32
	PrivateData                                        Bool32
	ShaderDemoteToHelperInvocation                     Bool32
	ShaderTerminateInvocation                          Bool32
	SubgroupSizeControl                                Bool32
	ComputeFullSubgroups                               Bool32
	Synchronization2                                   Bool32
	TextureCompressionASTC_HDR                         Bool32
	ShaderZeroInitializeWorkgroupMemory                Bool32
	DynamicRendering                                   Bool32
	ShaderIntegerDotProduct                            Bool32
	Maintenance4                                       Bool32
}

type PhysicalDeviceCooperativeMatrixFeatures struct {
	SType                               StructureType
	PNext                               unsafe.Pointer
	CooperativeMatrix                   Bool32
	CooperativeMatrixRobustBufferAccess Bool32
}

type PhysicalDeviceShaderBfloat16Features struct {
	SType                           StructureType
	PNext                           unsafe.Pointer
	ShaderBFloat16Type              Bool32
	ShaderBFloat16DotProduct        Bool32
	ShaderBFloat16CooperativeMatrix Bool32
}

type PhysicalDeviceShaderFloat8Features struct {
	SType                         StructureType
	PNext                         unsafe.Pointer
	ShaderFloat8                  Bool32
	ShaderFloat8CooperativeMatrix Bool32
}

type CooperativeMatrixProperties struct {
	SType                  StructureType
	PNext                  unsafe.Pointer
	MSize                  uint32
	NSize                  uint32
	KSize                  uint32
	AType                  ComponentType
	BType                  ComponentType
	CType                  ComponentType
	ResultType             ComponentType
	SaturatingAccumulation Bool32
	Scope                  uint32
}

type Extent3D struct {
	Width, Height, Depth uint32
}

type QueueFamilyProperties struct {
	QueueFlags                  Flags
	QueueCount                  uint32
	TimestampValidBits          uint32
	MinImageTransferGranularity Extent3D
}

type MemoryType struct {
	PropertyFlags Flags
	HeapIndex     uint32
}

type MemoryHeap struct {
	Size  DeviceSize
	Flags Flags
}

type PhysicalDeviceMemoryProperties struct {
	MemoryTypeCount uint32
	MemoryTypes     [MaxMemoryTypes]MemoryType
	MemoryHeapCount uint32
	MemoryHeaps     [MaxMemoryHeaps]MemoryHeap
}

type PhysicalDeviceMemoryProperties2 struct {
	SType            StructureType
	PNext            unsafe.Pointer
	MemoryProperties PhysicalDeviceMemoryProperties
}

type PhysicalDeviceMemoryBudgetProperties struct {
	SType      StructureType
	PNext      unsafe.Pointer
	HeapBudget [MaxMemoryHeaps]DeviceSize
	HeapUsage  [MaxMemoryHeaps]DeviceSize
}

type DeviceQueueCreateInfo struct {
	SType            StructureType
	PNext            unsafe.Pointer
	Flags            Flags
	QueueFamilyIndex uint32
	QueueCount       uint32
	PQueuePriorities *float32
}

type DeviceCreateInfo struct {
	SType                   StructureType
	PNext                   unsafe.Pointer
	Flags                   Flags
	QueueCreateInfoCount    uint32
	PQueueCreateInfos       *DeviceQueueCreateInfo
	EnabledLayerCount       uint32
	PPEnabledLayerNames     **byte
	EnabledExtensionCount   uint32
	PPEnabledExtensionNames **byte
	PEnabledFeatures        *PhysicalDeviceFeatures
}

type MemoryAllocateInfo struct {
	SType           StructureType
	PNext           unsafe.Pointer
	AllocationSize  DeviceSize
	MemoryTypeIndex uint32
}

type MemoryDedicatedAllocateInfo struct {
	SType  StructureType
	PNext  unsafe.Pointer
	Image  uint64
	Buffer Buffer
}

type MappedMemoryRange struct {
	SType  StructureType
	PNext  unsafe.Pointer
	Memory DeviceMemory
	Offset DeviceSize
	Size   DeviceSize
}

type MemoryRequirements struct {
	Size           DeviceSize
	Alignment      DeviceSize
	MemoryTypeBits uint32
}

type BufferCreateInfo struct {
	SType                 StructureType
	PNext                 unsafe.Pointer
	Flags                 Flags
	Size                  DeviceSize
	Usage                 Flags
	SharingMode           uint32
	QueueFamilyIndexCount uint32
	PQueueFamilyIndices   *uint32
}

type ShaderModuleCreateInfo struct {
	SType    StructureType
	PNext    unsafe.Pointer
	Flags    Flags
	CodeSize uintptr
	PCode    *uint32
}

type DescriptorSetLayoutBinding struct {
	Binding            uint32
	DescriptorType     uint32
	DescriptorCount    uint32
	StageFlags         Flags
	PImmutableSamplers unsafe.Pointer
}

type DescriptorSetLayoutCreateInfo struct {
	SType        StructureType
	PNext        unsafe.Pointer
	Flags        Flags
	BindingCount uint32
	PBindings    *DescriptorSetLayoutBinding
}

type PushConstantRange struct {
	StageFlags Flags
	Offset     uint32
	Size       uint32
}

type PipelineLayoutCreateInfo struct {
	SType                  StructureType
	PNext                  unsafe.Pointer
	Flags                  Flags
	SetLayoutCount         uint32
	PSetLayouts            *DescriptorSetLayout
	PushConstantRangeCount uint32
	PPushConstantRanges    *PushConstantRange
}

type PipelineShaderStageCreateInfo struct {
	SType               StructureType
	PNext               unsafe.Pointer
	Flags               Flags
	Stage               Flags
	Module              ShaderModule
	PName               *byte
	PSpecializationInfo unsafe.Pointer
}

type PipelineShaderStageRequiredSubgroupSizeCreateInfo struct {
	SType                StructureType
	PNext                unsafe.Pointer
	RequiredSubgroupSize uint32
}

type ComputePipelineCreateInfo struct {
	SType              StructureType
	PNext              unsafe.Pointer
	Flags              Flags
	Stage              PipelineShaderStageCreateInfo
	Layout             PipelineLayout
	BasePipelineHandle Pipeline
	BasePipelineIndex  int32
}

type CommandPoolCreateInfo struct {
	SType            StructureType
	PNext            unsafe.Pointer
	Flags            Flags
	QueueFamilyIndex uint32
}

type CommandBufferAllocateInfo struct {
	SType              StructureType
	PNext              unsafe.Pointer
	CommandPool        CommandPool
	Level              uint32
	CommandBufferCount uint32
}

type CommandBufferBeginInfo struct {
	SType            StructureType
	PNext            unsafe.Pointer
	Flags            Flags
	PInheritanceInfo unsafe.Pointer
}

type MemoryBarrier struct {
	SType         StructureType
	PNext         unsafe.Pointer
	SrcAccessMask Flags
	DstAccessMask Flags
}

type BufferCopy struct {
	SrcOffset DeviceSize
	DstOffset DeviceSize
	Size      DeviceSize
}

type DescriptorBufferInfo struct {
	Buffer Buffer
	Offset DeviceSize
	Range  DeviceSize
}

type WriteDescriptorSet struct {
	SType            StructureType
	PNext            unsafe.Pointer
	DstSet           uint64
	DstBinding       uint32
	DstArrayElement  uint32
	DescriptorCount  uint32
	DescriptorType   uint32
	PImageInfo       unsafe.Pointer
	PBufferInfo      *DescriptorBufferInfo
	PTexelBufferView unsafe.Pointer
}

type SemaphoreTypeCreateInfo struct {
	SType         StructureType
	PNext         unsafe.Pointer
	SemaphoreType uint32
	InitialValue  uint64
}

type SemaphoreCreateInfo struct {
	SType StructureType
	PNext unsafe.Pointer
	Flags Flags
}

type TimelineSemaphoreSubmitInfo struct {
	SType                     StructureType
	PNext                     unsafe.Pointer
	WaitSemaphoreValueCount   uint32
	PWaitSemaphoreValues      *uint64
	SignalSemaphoreValueCount uint32
	PSignalSemaphoreValues    *uint64
}

type SubmitInfo struct {
	SType                StructureType
	PNext                unsafe.Pointer
	WaitSemaphoreCount   uint32
	PWaitSemaphores      *Semaphore
	PWaitDstStageMask    *Flags
	CommandBufferCount   uint32
	PCommandBuffers      *CommandBuffer
	SignalSemaphoreCount uint32
	PSignalSemaphores    *Semaphore
}

type SemaphoreWaitInfo struct {
	SType          StructureType
	PNext          unsafe.Pointer
	Flags          Flags
	SemaphoreCount uint32
	PSemaphores    *Semaphore
	PValues        *uint64
}

// CString returns s as a NUL-terminated C string, in Go memory.
func CString(s string) *byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return &b[0]
}

// CStrings returns ss as an array of C strings, for the PP*Names fields.  It
// returns nil for an empty ss.
func CStrings(ss []string) **byte {
	if len(ss) == 0 {
		return nil
	}
	ps := make([]*byte, len(ss))
	for i, s := range ss {
		ps[i] = CString(s)
	}
	return &ps[0]
}

// GoString returns the NUL-terminated string at the start of b.
func GoString(b []byte) string {
	for i, c := range b {
		if c == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}
