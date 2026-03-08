load("@rules_swift//swift:swift.bzl", "swift_library", "swift_test")
load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

# OpenCL Headers and Framework
cc_library(
    name = "OpenCL_Support",
    hdrs = glob(["include/OpenCL/*.h"]),
    includes = ["include"],
    linkopts = ["-framework OpenCL"],
)

swift_library(
    name = "GpuCompute",
    srcs = glob(["src/*.swift"]),
    deps = [":OpenCL_Support"],
    module_name = "GpuCompute",
)

swift_test(
    name = "GemmTests",
    srcs = glob(["tests/*.swift"]),
    deps = [":GpuCompute"],
)
