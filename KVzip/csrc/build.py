# ------------------------------------------------------------------------------
# Codes modified from AdaKV
# Licensed under The MIT License
# GitHub Repository: https://github.com/FFY0/AdaKV
# ------------------------------------------------------------------------------
import os
import subprocess
from pathlib import Path

from packaging.version import Version, parse
from setuptools import find_packages, setup
from torch.utils.cpp_extension import (
    CUDA_HOME,
    BuildExtension,
    CppExtension,
    CUDAExtension,
)

# package name managed by pip, which can be remove by `pip uninstall tiny_pkg`
PACKAGE_NAME = "tiny_pkg"


def _nvidia_include_dirs():
    """Locate nvidia-* wheel include dirs in the active environment (instead of hardcoding)."""
    import site
    libs = ["cusparse", "cublas", "cusolver", "cuda_runtime", "cufft", "curand", "cusparselt"]
    roots = list(site.getsitepackages())
    if hasattr(site, "getusersitepackages"):
        roots.append(site.getusersitepackages())
    for root in roots:
        base = os.path.join(root, "nvidia")
        if not os.path.isdir(base):
            continue
        dirs = [os.path.join(base, lib, "include") for lib in libs
                if os.path.isdir(os.path.join(base, lib, "include"))]
        if dirs:
            return dirs
    return []

ext_modules = []
generator_flag = []
cc_flag = []
# 1. Target NVIDIA A100, RTX3090 (Ampere)
cc_flag.append("-gencode")
cc_flag.append("arch=compute_80,code=sm_80")

# 2. Target NVIDIA H100 (Hopper)
cc_flag.append("-gencode")
cc_flag.append("arch=compute_90,code=sm_90")

# 3. Target NVIDIA RTX 5060 (Blackwell)
cc_flag.append("-gencode")
cc_flag.append("arch=compute_120,code=sm_120")


# helper function to get cuda version
def get_cuda_bare_metal_version(cuda_dir):
    raw_output = subprocess.check_output([cuda_dir + "/bin/nvcc", "-V"], universal_newlines=True)
    output = raw_output.split()
    release_idx = output.index("release") + 1
    bare_metal_version = parse(output[release_idx].split(",")[0])

    return raw_output, bare_metal_version


# if CUDA_HOME is not None:
#     _, bare_metal_version = get_cuda_bare_metal_version(CUDA_HOME)
#     if bare_metal_version >= Version("11.8"):
#         cc_flag.append("-gencode")
#         cc_flag.append("arch=compute_90,code=sm_90")

# ninja build does not work unless include_dirs are abs path
this_dir = os.path.dirname(os.path.abspath(__file__))

# cuda module
ext_modules.append(
    CUDAExtension(
        # package name for import
        name="tiny_api_cuda",
        sources=[
            "csrc/cuda_api.cu",
        ],
        extra_compile_args={
            # add c compile flags
            "cxx": ["-O3", "-std=c++17"] + generator_flag,
            # add nvcc compile flags
            "nvcc": [
                "-O3",
                "-std=c++17",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "--use_fast_math",
                "-lineinfo",
                "--ptxas-options=-v",
                "--ptxas-options=-O2",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
            ] + generator_flag + cc_flag,
        },
        include_dirs=[
            Path(this_dir) / "csrc",
            Path(this_dir) / "include",
            *_nvidia_include_dirs(),
        ],
    ))

setup(
    name=PACKAGE_NAME,
    packages=find_packages(exclude=(
        "build",
        "csrc",
        "include",
        "tests",
        "dist",
        "docs",
        "benchmarks",
        "tiny_pkg.egg-info",
    )),
    description="Tiny cuda and c api binding for pytorch.",
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.7",
    install_requires=[
        "torch",
        "einops",
        "packaging",
        "ninja",
    ],
)
