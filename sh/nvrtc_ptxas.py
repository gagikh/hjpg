"""Planning toolchain: compile a kernel file's device code without a CUDA toolkit, to check that it builds
for sm_90a and to read its registers / spills before the first run on the cluster.

NVRTC compiles the file with HJPG_NVRTC (device code only) to PTX for compute_90a; ptxas -arch=sm_90a -v
assembles it and prints registers, spills, barriers. Everything comes from pip:
    pip install "nvidia-cuda-nvrtc-cu12==12.8.*" "nvidia-cuda-nvcc-cu12==12.8.*" "nvidia-cuda-runtime-cu12==12.8.*"
usage: python sh/nvrtc_ptxas.py src/probe_transform_wgmma.cu        (PTX and cubin go to $TMPDIR or /tmp)
"""
import ctypes
import importlib.util
import os
import subprocess
import sys
import tempfile


def nvidia_dir():
    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("pip packages nvidia-cuda-nvrtc-cu12 / -nvcc-cu12 / -runtime-cu12 not found")
    return list(spec.submodule_search_locations)[0]


def main():
    P = nvidia_dir()
    nv = ctypes.CDLL(os.path.join(P, "cuda_nvrtc", "lib", "libnvrtc.so.12"))
    path = sys.argv[1]
    src = open(path, "rb").read()
    prog = ctypes.c_void_p()
    if 0 != nv.nvrtcCreateProgram(ctypes.byref(prog), src, os.path.basename(path).encode(), 0, None, None):
        sys.exit("nvrtcCreateProgram failed")
    opts = [b"--gpu-architecture=compute_90a", b"-DHJPG_NVRTC", b"-std=c++17", b"-default-device",
            ("-I" + os.path.join(P, "cuda_runtime", "include")).encode(),
            ("-I" + os.path.dirname(os.path.abspath(path))).encode()]   # the file's own folder (src/*.cuh)
    rc = nv.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
    n = ctypes.c_size_t()
    nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetProgramLog(prog, log)
    if log.value.strip():
        print(log.value.decode())
    if 0 != rc:
        sys.exit("NVRTC failed")
    nv.nvrtcGetPTXSize(prog, ctypes.byref(n))
    ptx = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetPTX(prog, ptx)
    out = os.path.join(tempfile.gettempdir(), os.path.basename(path) + ".ptx")
    with open(out, "wb") as f:
        f.write(ptx.value)
    r = subprocess.run([os.path.join(P, "cuda_nvcc", "bin", "ptxas"), "-arch=sm_90a", "-v", out, "-o", out + ".cubin"],
                       capture_output=True, text=True)
    print(r.stdout + r.stderr)
    print(f"wgmma instructions in the PTX: {ptx.value.decode().count('wgmma.mma_async')}")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
