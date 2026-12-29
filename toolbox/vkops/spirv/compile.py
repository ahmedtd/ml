"""Compiles coopmat.comp's variants to SPIR-V, next to it.

It calls libshaderc (Debian and Ubuntu: libshaderc1) directly, so it doesn't
need glslc. It's run by "go generate" in the parent directory.
"""

import ctypes
import hashlib
import pathlib

DIR = pathlib.Path(__file__).parent
SOURCE = DIR / "coopmat.comp"

# Keep in sync with coopmat.go (coopSources and denseSPIRV).
VARIANTS = {
    "dense": ["TRANSB", "BIAS"],
    "dense-f16": ["TRANSB", "BIAS", "B_F16"],
    "dense-f8": ["TRANSB", "BIAS", "B_F8"],
    "dense-f8b128": ["TRANSB", "BIAS", "B_F8B128"],
    "matmul": [],
    "matmul-transb": ["TRANSB"],
    "matmul-acc": ["ACCUM"],
    "matmul-acc-transa": ["ACCUM", "TRANSA"],
    "matmul-acc-transb": ["ACCUM", "TRANSB"],
}

COMPUTE_SHADER = 2  # shaderc_compute_shader
VULKAN, VULKAN_1_2 = 0, (1 << 22) | (2 << 12)
SPIRV_1_5 = 0x010500
OPTIMIZE_PERFORMANCE = 2


def compile_variant(lib, source: bytes, macros: list[str]) -> bytes:
    compiler = ctypes.c_void_p(lib.shaderc_compiler_initialize())
    options = ctypes.c_void_p(lib.shaderc_compile_options_initialize())
    lib.shaderc_compile_options_set_target_env(options, VULKAN, VULKAN_1_2)
    lib.shaderc_compile_options_set_target_spirv(options, SPIRV_1_5)
    lib.shaderc_compile_options_set_optimization_level(options, OPTIMIZE_PERFORMANCE)
    for name in macros:
        n = name.encode()
        lib.shaderc_compile_options_add_macro_definition(
            options, n, ctypes.c_size_t(len(n)), None, ctypes.c_size_t(0))
    result = ctypes.c_void_p(lib.shaderc_compile_into_spv(
        compiler, source, ctypes.c_size_t(len(source)), COMPUTE_SHADER,
        SOURCE.name.encode(), b"main", options))
    if lib.shaderc_result_get_compilation_status(result) != 0:
        raise SystemExit(lib.shaderc_result_get_error_message(result).decode())
    return ctypes.string_at(lib.shaderc_result_get_bytes(result), lib.shaderc_result_get_length(result))


def main():
    lib = ctypes.CDLL("libshaderc.so.1")
    for f in ("shaderc_compiler_initialize", "shaderc_compile_options_initialize",
              "shaderc_compile_into_spv", "shaderc_result_get_bytes"):
        getattr(lib, f).restype = ctypes.c_void_p
    lib.shaderc_result_get_error_message.restype = ctypes.c_char_p
    lib.shaderc_result_get_length.restype = ctypes.c_size_t

    source = SOURCE.read_bytes()
    for name, macros in VARIANTS.items():
        (DIR / f"{name}.spv").write_bytes(compile_variant(lib, source, macros))
    # A test checks this, to catch a source change without a recompile.
    (DIR / "coopmat.comp.sha256").write_text(hashlib.sha256(source).hexdigest() + "\n")


if __name__ == "__main__":
    main()
