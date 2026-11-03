# 局部重光照 v1：迁移与初步测试

本分支交付数据准备、严格冻结辅助工具、格式导入渲染门槛和 FlowEdit 六图预览接口。**完整 P0/P1/G3D 训练循环、方向光/阴影适配及跨视角损失尚未完成，不是完整训练 launcher。** 实验规格见 `chaos_canyon_relighting_experiment_plan.md` 和 `../configs/chaos_canyon_relighting_pilot.json`。

## 已完成的初步测试

2026-11-03 的本机测试：Python 3.10、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、CUDA toolkit 12.8，A100 架构 sm80。

- GS-IR rasterizer、gs_ir、nvdiffrast 编译成功；官方 renderer、material、FlowEditFLUX sampler 可导入。这是编译和导入测试，不是 CUDA kernel 或官方场景烟测。
- CPU 真实数据核验通过：75 图为 53 train / 12 validation / 10 test；原 train/test 身份不变。缩放内参投影差最大约 5.7e-14 px。
- 三种导出格式的 xyz、scale、rotation、opacity 字段哈希一致；源滤波参数烘焙的有效尺度/透明度差分别约 4.5e-8 / 5.4e-7。
- 原始 150 m 核心区加 20 m 上下文为 1,696,377 点；按预算缩至约 130 m 核心区，完整保留 1,389,503 点，其中核心 891,978 点，未随机删点。米制与方位来自 GPS 粗估，地理配准未验收。
- 拟定六验证视图：DJI_0181、0253、0301、0176、0297、0179；位置和相机旋转共同分散选取。两类轨迹为 288/432 帧、24fps，尚未实际渲染。
- 5 项单元/接口测试通过：实际 Adam 步确认 normal/material/SH 阶段都不能更新 geometry，metallic 保持固定；粗糙度在材质阶段 2000 步前冻结。其余测试覆盖 SH 排列、FLUX 补边还原、繁忙 GPU 拒绝，以及真实 FlowEdit/diffusers 在 CPU 上的调度和 latent pack/unpack（零预测器、无权重）。
- 本地 FLUX 的 transformer、text encoder、VAE safetensors 分片头与索引完整；未把权重加入 Git。

**未执行的 GPU 项**：所有八卡当时占用约 74–81GB、利用率接近 100%，未启动官方样例、导入渲染、六图编辑或任何优化。导入 PSNR≥35dB、alpha/depth 遮挡覆盖、独立法线与材质质量均未验收。投影视锥代理覆盖不是可见性验收。不可据此宣称两个实验路线已跑通。

## 依赖安装

进入本分支后，先在 CUDA-enabled PyTorch 环境中设置对应 toolkit。测试过的组合如下；已有兼容环境可复用 PyTorch，不修改原训练环境：

```bash
conda create -n skyfall-relighting python=3.10
conda activate skyfall-relighting
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
export CUDA_HOME=/usr/local/cuda-12.8
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=8
bash scripts/setup_relighting.sh /absolute/path/to/relighting-venv
```

安装脚本初始化必要子模块，应用两个幂等 CUDA 整数头文件补丁，并安装额外依赖。GS-IR 固定为 `e5a030b3957c11bb70d893cbb74835065d87ee72`，FlowEdit 为 `e0f2e0ade726e9acb6e6be7d039f629dce5cb529`，nvdiffrast 为 `253ac4fcea7de5f396371124af597e6cc957bfae`。GS-IR 官方未登记 nvdiffrast 为子模块，因此安装脚本单独检出固定版本。不同 Torch/CUDA 组合仍需重新编译和运行 GPU 检查。

```bash
/absolute/path/to/relighting-venv/bin/python -m unittest discover -s tests -p 'test_chaos_relight_*.py' -v
```

## 迁移数据

更省时的方式是直接复制已准备目录：

`/datacc05/hongjiacheng/3dgs-scene-data/chaos_canyon_experiments/RELIGHT_CHAOS_PILOT_v1`

保留其中 `data/`、`geometry/`、`source_snapshot/`、`audit/`、`trajectories/`、坐标/光照 JSON 与 `frozen_input_hashes.json`。新脚本可用相机快照独立检查，不要求旧服务器原始数据仍位于原路径。六视角、相机轨迹和基线场景均为同一坐标，不再归一化。GL/Blender 相机接口不能直接消费这里的 OpenCV c2w。

若要重建准备过程，需复制：

1. 原 675 图数据集，含 images、transforms_train/test.json、split.json。
2. E1_uav 的 fused_30000.ply 和 point_cloud/iteration_30000/point_cloud.ply，必须保持对应点顺序。
3. 旧候选准备缓存中的 gps_coarse.npz、colmap_points_local.npy。这里只使用 GPS 粗变换；不依赖未经验收的精细 LAS 配准。

```bash
python scripts/chaos_relight_prepare.py \
  --dataset /new/data/chaos_canyon_stage1_filtered \
  --source-model /new/data/E1_uav \
  --registration-cache /new/data/registration_cache \
  --output /new/results/RELIGHT_CHAOS_PILOT_v1
```

输出目录必须不存在。默认配置中的本机路径可由这些 CLI 参数覆盖。96 图是目标，脚本允许冻结真实数量，但要求至少 64 总图与 8 张原 test；任何训练/验证图均来自原 train。所有图先保留完整画面缩至 768×577，最终核心区掩码需通过 GPU alpha/depth 审计生成，当前没有伪造掩码。

## 其他服务器的首批 GPU 检查

下列命令中的 `python` 指安装后的 relighting venv。先修改本机 ROOT、WEIGHTS；GPU 编号仅为示例，必须选择实际空闲卡。工具在加载模型前检查卡占用，不会等待或终止其他进程。

```bash
RELIGHT_ROOT=/new/results/RELIGHT_CHAOS_PILOT_v1
RELIGHT_WEIGHTS=/new/models/FLUX.1-dev
python scripts/chaos_relight_verify.py --root "$RELIGHT_ROOT" --weights "$RELIGHT_WEIGHTS"
python scripts/chaos_relight_import_gate.py --root "$RELIGHT_ROOT" --backend source --gpu 0
python scripts/chaos_relight_import_gate.py --root "$RELIGHT_ROOT" --backend skyfall --gpu 0
python scripts/chaos_relight_import_gate.py --root "$RELIGHT_ROOT" --backend gsir --gpu 0
python scripts/chaos_relight_import_gate.py --root "$RELIGHT_ROOT" --backend compare
```

三个 backend 分独立进程避免 Python 的 scene/utils 同名模块冲突。原始局部模型与烘焙后的 Skyfall、以及 Skyfall 与 GS-IR，六图均需达到 35dB 门槛；depth/alpha 仅在同一 Skyfall 渲染器中比较。当前 GS-IR 默认像素低通是 0.3，Skyfall 使用 kernel=0.1 且含能量补偿，因此不能预先保证跨渲染器门槛通过；失败应先定位滤波与导入差异。`compare` 不会自动开启训练。

生成线先生成计划，再试一个 profile/n_max 的六张验证图：

```bash
python scripts/chaos_relight_flowedit.py --root "$RELIGHT_ROOT"
python scripts/chaos_relight_flowedit.py \
  --root "$RELIGHT_ROOT" --weights "$RELIGHT_WEIGHTS" \
  --execute --gpu 1 --profile afternoon --n-max 8
```

本地权重目录需有 model_index.json、scheduler、tokenizer/tokenizer_2、text_encoder/text_encoder_2、transformer、vae 的 diffusers 布局；只有一个 flux1-dev.safetensors 不够。三种 profile × n_max={8,12,16} 共 54 个验证候选任务，默认只写计划。每个任务保存世界光源在相机坐标的方向语义、源/目标山谷提示词和 seed；同图同 profile 在三种 n_max 下用同一个 seed。不会调用旧城市卫星图默认提示词，也不会逐图随机 n_max。

768×577 图像向右/下 reflect-pad 到 16 倍数，解码后严格 unpad，不裁掉原图底部，不静默缩放。输出是未定标 LDR，不施加物理夜景 +12EV。脚本保存模型加载、每图耗时和 allocated/reserved 显存；不覆盖已有编辑结果，也不生成训练图或启动 IDU。

## 下一批实现与门槛

1. 官方小场景烟测及共享几何导入门槛；冻结真实 alpha/depth、核心区和稳定岩石掩码。
2. 把 `chaos_relight_freeze.make_optimizer` 接入独立 normal 3000 / P0 material 10000 的训练循环、baking 与验证；当前辅助函数不是完整训练实现。
3. P1 世界方向光、sky-only 环境与显式几何阴影，合成遮挡物测试、2048/4096 shadow map、HDR 输出与固定曝光。
4. 生成式训练图冻结后，实现仅 SH 的 3000 步拟合与遮挡/深度一致重投影损失，含傍晚无一致性消融。
5. 先完成 500 步和六图实测，再估算正式资源；S0/S1 未过不得直接跑完整实验。

既有 DEM/LAS 配准仍未验收，未参与本轮 GS 阴影。照片多视图同源误差不能当成独立几何真值。
