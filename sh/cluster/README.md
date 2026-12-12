# Cluster folder (one-time setup)

`sh/remote_run.sh` copies the binary to `~/hjpg` on the cluster (`$CLUSTER`) and submits it with
`sbatch submit.sh <binary> <args>`. The folder needs, once:

```
~/hjpg/submit.sh      this folder's submit.sh
~/hjpg/logs/          Slurm output (logs/hjpg_<job>.log)
~/hjpg/lib-cu13/      the CUDA 13 libraries the binary needs (cufft, nvidia-ml, ...); and libcufft
```

Copy it the way `sh/remote_run.sh` reaches the cluster (through this machine; the build machine cannot reach it),
e.g. `scp sh/cluster/submit.sh $CLUSTER:hjpg/` after `mkdir -p hjpg/logs` there.

On the build machine (`$BUILD_HOST`), once:

```
cd ~/workspace && git clone https://github.com/gagikh/hjpg.git
mkdir -p build-hjpg && cd build-hjpg
cmake -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=90a-real ../hjpg
```
