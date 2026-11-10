# AlphaQCM Linux 部署

官方提交 `dffc695f9ea54e6a54e4dac86ee357be314fead4`，本地分支 `codex/alphaqcm-deployment`。首轮只验收 QR-DQN。

## 重建环境

从本仓库根目录在 Bash 中运行。Ubuntu 22.04 x86_64 使用 Python 3.8.20，由 uv 0.13.7 安装。Gym 0.21.0 需要用固定的旧版工具构建，下载后先校验源码包。

```bash
mkdir -p .uv-cache
python3 -m pip install --target .uv-cache/bootstrap uv==0.13.7
uv_bin="$PWD/.uv-cache/bootstrap/bin/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.python" UV_CACHE_DIR="$PWD/.uv-cache/packages"
"$uv_bin" python install 3.8.20 --no-bin
"$uv_bin" venv --python 3.8.20 .venv
"$uv_bin" pip install --python .venv/bin/python pip==23.0.1 setuptools==65.5.0 wheel==0.38.4

gym="$PWD/.uv-cache/gym-0.21.0.tar.gz"
curl -fsSL 'https://files.pythonhosted.org/packages/4b/48/920cea66177b865663fde5a9390a59de0ef3b642ad98106ac1d8717d7005/gym-0.21.0.tar.gz' -o "$gym"
printf '%s  %s\n' 0fd1ce165c754b4017e37a617b097c032b8c3feb8a0394ccc8777c7c50dddff3 "$gym" | sha256sum -c -
.venv/bin/python -m pip install --no-deps --no-build-isolation "$gym"
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements-linux.lock.txt
.venv/bin/python -m pip check
```

此次从已验证的 AlphaForge Linux 包集初始化独立环境，并加入官方训练封装使用的 Gymnasium 0.29.1。验收使用 Python 3.8.20、PyTorch 2.0.1+cu118、NumPy 1.24.4、pandas 1.5.3 和 PyQLib 0.9.6。与官方 Conda 环境相比，Python、PyTorch、NumPy、PyQLib 和 TensorBoard 采用本机已验收的版本。依赖锁含该环境的全部包；其中 Gym 0.21.0 属于共享依赖，QR-DQN 公式环境使用 Gymnasium。

## 数据和短跑

使用 AlphaGen 的前复权 Tushare 沪深 300 Qlib 快照。收益标签为 `Close[t+20] / Close[t] - 1`。2018 年训练、2019 年验证各剔除尾部 20 个特征日，分别保留 223 和 224 日。短跑不加载测试集。保留官方 128 样本批量、3 步回放和其余 QR-DQN 参数，预热 160 步，训练预算 256 步。官方训练循环在当前公式回合结束时停止，实际步数由 `run.json` 记录。

从能访问 NVIDIA 设备的终端运行。以下使用物理卡 0，进程内映射为逻辑卡 0。

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export ALPHAQCM_QLIB_DIR="$(realpath ../AlphaGen/data/tushare-csi300)"
export MPLCONFIGDIR="$PWD/out/mpl"
.venv/bin/python -c 'import torch, qlib, gymnasium; x=torch.eye(2,device="cuda:0"); assert torch.equal(x @ x,x); print(torch.cuda.get_device_name(0),torch.__version__,qlib.__version__,gymnasium.__version__)'
for run in plan5smoke plan5smoke_repeat; do
  mkdir -p "out/$run"
  { time .venv/bin/python -u train_qcm.py --model qrdqn --seed 0 --pool 10 --instruments csi300 --train-start 2018-01-01 --train-end 2018-12-31 --valid-start 2019-01-01 --valid-end 2019-12-31 --validation-only --start-steps 160 --num-steps 256 --output-dir "out/$run"; } > "out/$run/train.log" 2>&1
  { time .venv/bin/python -u evaluate_pool.py "out/$run/pool.json" --output "out/$run/validation.json"; } > "out/$run/evaluate.log" 2>&1
done
```

`pool.json` 记录公式及官方池权重，`model/final/` 保存网络检查点。独立的 `evaluate_pool.py` 按官方组合器重读公式和权重，输出 `validation.json`。结果仅用于部署验收。

两次实跑均执行 270 步、111 次学习更新，保存同一个公式和权重。独立评估的 IC 为 0.05671655，Rank IC 为 0.11338565。对比文件为 `out/plan5-comparison.json`。上游 Rank IC 的并列排名矩阵与整数排名在 CUDA 上无法直接相乘，适配将排名转换为矩阵浮点类型，并用带并列与缺失值的样例核对了计算结果。
