# crack-seg 实例分割与服务器部署

使用原版 VMamba-T + Mask R-CNN，在 COCO 权重基础上微调裂缝实例分割。
训练配置为 `detection/configs/crack/mask_rcnn_vmamba_t_crack.py`。

## Linux 服务器快速开始

支持 Linux x86_64、NVIDIA GPU（Ampere/Ada/Hopper）及可用的 NVIDIA 驱动。
主机需要 `git`、`curl`、`tar`、`bzip2`。安装器将 Python 和 GCC 装进项目独立环境，
复用现有 CUDA 12.1；没有兼容 CUDA 时安装独立的小型编译工具链。
不改动系统 Python 或系统 CUDA，不需要 sudo。
固定 PyTorch 2.1.0/cu121 的这套环境不支持 Blackwell GPU；这类服务器需另行升级整套依赖。

```bash
git clone https://github.com/XiaowangjiAaa/VMamba.git
cd VMamba
bash scripts/setup_linux.sh
source scripts/activate_server.sh
python scripts/prepare_crack_assets.py --download-data
bash detection/tools/train_crack.sh
```

安装脚本会下载本地 micromamba，创建 `.server-env`，安装 Python 3.10、
GCC 11、PyTorch 2.1.0、MMCV 2.1.0、MMDetection 3.3.0 等依赖，
并编译本项目的 `selective_scan_cuda_oflex`。MMCV 使用预编译 CUDA wheel。
只安装本地算子，不需要额外安装 mamba-ssm。

CUDA 编译工具链优先选择 `.cuda-build` 或系统 `/usr/local/cuda-12.1`。
没有兼容版本时，按 `scripts/cuda-build-linux-64.lock` 的精确 URL/校验值安装
5 个 NVIDIA 包到 `.cuda-build`，总下载约 57 MB，无依赖求解。
不安装完整 `cuda-toolkit` 元包、Nsight、cuBLAS 静态库等训练不需要的组件。
源码使用 CUDAStream/CUDAGuard 的直接头文件，避免通过 CUDAContext 间接引入
cuBLAS/cuSPARSE/cuSOLVER 的开发头文件；计算逻辑不变。

建议预留至少 15 GB 磁盘空间用于环境、安装缓存、数据和训练输出。
编译并发默认 4，可使用 `MAX_JOBS=2 bash scripts/setup_linux.sh` 降低内存占用。
可用绝对路径自定义环境：`VMAMBA_ENV_DIR=/path/to/env bash scripts/setup_linux.sh`；
后续激活时也需设置相同的 `VMAMBA_ENV_DIR`。

每次打开新终端后：

```bash
cd /path/to/VMamba
source scripts/activate_server.sh
```

若旧安装器在 Conda 激活阶段报 `ADDR2LINE: unbound variable`，安装会在 PyTorch
安装前中断。更新代码后直接重跑安装器即可复用已创建的环境和下载文件：

```bash
git pull --ff-only
bash scripts/setup_linux.sh
source scripts/activate_server.sh
bash scripts/setup_linux.sh --check
```

激活脚本仅在执行 Conda hook 时临时关闭 `nounset`，结束后恢复调用者的设置。

如果 PyTorch/MMCV 已安装，但扫描算子因 CUDA 版本不匹配或完整 Toolkit
下载失败而未编译，使用以下修复模式，复用 Python 包与缓存：

```bash
git pull --ff-only
MAX_JOBS=2 bash scripts/setup_linux.sh --repair-cuda
source scripts/activate_server.sh
bash scripts/setup_linux.sh --check
```

修复不会再次求解旧 `.server-env` 中的 CUDA Toolkit 元包，也不会重新拉取
其 Nsight/静态库依赖。旧环境保留不删，新编译使用独立的 CUDA 12.1 前缀。
编译前验证 nvcc 与 runtime 头文件，安装后实际执行 GPU 前向和反向检查。
显式选择其他兼容工具链可设置 `VMAMBA_CUDA_HOME=/path/to/cuda-12.1`。

该最小工具链已在 WSL Linux 中实际安装并重新编译成 wheel；从新生成的
动态库执行 oflex CUDA 前向/反向及一次模型 AMP 训练更新均通过。
此验证覆盖编译和执行流程，服务器网络下载仍受目标机器的网络状况影响。

## 数据迁移与权重

Git 不提交训练日志、数据集、虚拟环境、模型权重和缓存。
`prepare_crack_assets.py` 自动下载官方原版 Tiny COCO 权重（`#v0det` 的
`vssmtiny_mask_rcnn_swin_fpn_coco_epoch_12.pth`），并生成单类别初始化权重。
它验证 backbone 深度与状态空间参数，不会把新版 Tiny 权重误用于旧版模型。

如果要使用与当前本地完全相同的数据，请先将整个 `crack-seg/` 文件夹传到
服务器项目根目录，再执行以下命令，不要使用下载选项：

```bash
python scripts/prepare_crack_assets.py
```

例如在本地 WSL 的项目根目录传输：

```bash
rsync -av --exclude '*.cache' crack-seg/ user@server:/path/to/VMamba/crack-seg/
```

如果服务器尚无数据，可以使用 `--download-data` 下载官方数据。
本地有 3719 张训练图，而官方数据发布说明为 3717 张；因此下载的数据未必与
本地版本完全一致。转换工具始终按实际文件统计，不依赖 YAML 注释。
已有图片不会被下载脚本覆盖；单独生成的 COCO JSON 可重新生成。
下载器兼容 ZIP 中直接包含 `images/`、`labels/` 或外层包含 `crack-seg/` 的
两种结构，统一解压到项目的 `crack-seg/`。已有 `.bootstrap/crack-seg.zip`
会被复用，旧版脚本因目录结构检查失败后无需重新下载。

本地当前统计：

| 划分 | 图片 | 实例 | 空标注图片 |
| --- | ---: | ---: | ---: |
| train | 3719 | 4906 | 0 |
| val | 200 | 249 | 1 |
| test | 112 | 148 | 0 |

每行 YOLO 多边形保留为一个独立实例，COCO 标注位于
`crack-seg/annotations/instances_{train,val,test}.json`。COCO 类别 ID=1，
名称为 `crack`，bbox 和 mask head 的 `num_classes=1`（背景不计入）。

初始化脚本只去掉 COCO 的 bbox 分类、bbox 回归、mask 分类输出层，共 6 个
weight/bias 张量，保留其余预训练参数。使用 `load_from`，不恢复 COCO 优化器状态。
原权重对应 depths=(2,2,9,2)、d_state=16、ssm_ratio=2，不能换成 `vssm1` 新版
Tiny。`forward_type='v03'` 使用当前源码支持的 oflex 后端，避开旧默认 v2/core 断言。

## 训练参数与轮数

默认 **batch size 16（每张 GPU）、梯度累积 1、100 epochs、640 分辨率、AMP**，
AdamW 学习率 `1e-4`，前 500 次迭代线性预热，第 70、90 轮学习率各乘 0.1。
单卡有效 batch 为 16；保留梯度检查点以减少显存占用。

100 轮是起始实验配置，而不是保证最优的固定轮数：本地训练集 3719 张，在 batch 16
下每轮约 233 步，100 轮约 2.33 万次更新，适合从 COCO 权重微调。
每轮在 val 集计算 bbox AP 和 mask AP，保存 `coco/segm_mAP` 最佳 checkpoint。
如果 100 轮末验证指标仍持续改善，可用新实验适当延长；最终以验证集最佳模型评估 test 集。

batch 16 的显存需求应在服务器上实测，不能由本地 batch 1 检查推断。
多卡时 batch 16 是每卡数量，若想按总 batch 自动缩放学习率，添加 `--auto-scale-lr`。

```bash
# 正式训练，输出到 work_dirs/vmamba_t_crack/
bash detection/tools/train_crack.sh

# 从该输出目录的最近一次 checkpoint 续训
bash detection/tools/train_crack.sh --resume
```

保留最近 3 个 epoch 的 checkpoint，并单独保存验证 mask mAP 最佳模型。
test 集仅用于最终评估，不参与模型选择。

## 检查与最终评估

```bash
# 依赖版本、GPU、MMCV CUDA NMS、oflex CUDA 前向和反向检查
bash scripts/setup_linux.sh --check

# 检查全部 mask、严格验证权重匹配，并运行 batch 1 的 GPU 训练步
python detection/tools/verify_crack_setup.py --smoke
```

完整环境安装脚本需要在目标服务器执行；本地既有 WSL 环境用于验证实际算子和模型兼容性，
不会被安装器改动。训练步检查不保存模型，也不启动完整训练。

训练后将下面文件名替换成输出目录中的实际最佳 checkpoint：

```bash
PYTHONPATH="$PWD/detection:${PYTHONPATH:-}" python detection/tools/test.py \
    detection/configs/crack/mask_rcnn_vmamba_t_crack.py \
    work_dirs/vmamba_t_crack/best_coco_segm_mAP_epoch_N.pth
```

该命令评估独立 test 集，实例分割主要关注 mask AP。
