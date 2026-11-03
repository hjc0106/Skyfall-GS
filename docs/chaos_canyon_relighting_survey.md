# Chaos Canyon 光照修改技术调研

核查日期：2026-11-03（Asia/Shanghai）。本次核查论文、作者主页、公开仓库 README / 文件目录及本地 Skyfall-GS 接口；没有安装、运行新方法，因此“有公开代码”不表示已在 Chaos Canyon 跑通。

## 建议

以可参数化控制太阳方向、强度、天空光和地形投影为主线，先做小范围逆渲染验证。GS-IR 适合建立第一条技术基线，Relightable3DGaussian 可作为显式可见性 / 阴影路线对照；需要更完整的多次反射时，再评估 PTIR-GS。不要将改曝光、旋转外观 SH 或启用现有 IDU 当作已经获得物理重光照。

另保留生成式视觉编辑分支，用于晴天、阴天、黄昏的效果探索；它与太阳方向精确可控、遮挡正确的三维重光照属于不同验收目标。

## 当前场景与接口

- E1_uav：590 张训练图、85 张测试图、16,692,799 个高斯；原始拍摄来自同次 UAV 测量，不能假定具备多时刻、多太阳方向的观测。阴影 / 曝光是否在航拍过程中变化，仍需单独审计。
- 本地 `gaussian_renderer/__init__.py:119` 使用外观 SH 计算颜色，`:129` 支持 `override_color`。前者没有分解反照率、入射光和可见性；后者可以作为外部着色结果的接入口，但不是现成 PBR 渲染器。
- `train.py:generate_idu_training_set` 及 README 的 Stage 2 是生成 / 修复图像后更新数据集。可借用其流程做光照编辑，但需要增加光照条件、几何保持、多视图约束；不能只替换提示词就宣称获得物理一致的太阳阴影。
- 当前模型有孔洞和新视角条带，不能直接把高斯短轴或渲染法线当作可靠地面法线。
- 配套 DEM / LAS 可以提供坡面及遮挡参考；当前几何实验 `GEOMETRY_INIT_COLMAP_v1/status.json` 仍为 `registration_accepted=false`，因此还不能无条件把其法线 / 阴影逐点套到 GS 上。

## 已核查的公开实现

| 方法 | 论文 / 年份 | 已确认的能力及输入 | 对本场景的判断 |
| --- | --- | --- | --- |
| [GS-IR](https://github.com/lzhnb/GS-IR) | CVPR 2024 | 几何训练、遮挡 baking、材质 / 光照分解，再用 HDR 环境图重光照；提供 Mip-NeRF 360 室外示例 | 第一条基线候选。可复用 RGB / COLMAP 数据，但必须适配其模型与阶段格式；其近似遮挡不能直接等同于准确山谷投影 |
| [Relightable3DGaussian / R3DG](https://github.com/NJU-3DV/Relightable3DGaussian) | ECCV 2024 | BRDF 分解及光线追踪可见性；真实数据准备包括深度、法线和掩码 | 阴影路线对照。需要独立 CUDA 扩展及数据适配；DTU / Tanks and Temples 等示例不证明公里级峡谷的效率或质量 |
| [LumiGauss](https://github.com/joaxkal/lumigauss) | WACV 2025 | 2DGS、环境光 / 阴影 SH；基于 NeRF-OSR；输入去畸变图、掩码、COLMAP 与划分 | 户外方法参考；需要 2DGS 训练。主要基于变化照明数据，低阶 SH 光照 / 传输对尖锐太阳阴影存在表示限制 |
| [R3GW](https://github.com/fraunhoferhhi/R3GW) | VISAPP 2026 | 3DGS PBR 前景、独立天空、逐图环境照明；README 要求 sky masks | 不作为山谷投影的首选：论文明确未显式建模阴影；向下航拍的少天空数据也需要额外适配检查 |
| [PTIR-GS](https://github.com/junkzhu/PTIR-GS) | 2026 预印本 | 基于 3DGRUT 的路径追踪逆渲染，显式光线可见性和多次反射；提供训练、渲染及重光照代码 | 全局光照进阶候选。需要另一套表示 / 环境，不能直接接本项目 checkpoint；整场 1669 万高斯的代价尚未测量 |

GS-IR README 已核对 `train.py → baking.py → train.py → relight.py` 工作流；R3DG README 为小写 `readme.md`，不能把最初的大写路径 404 当成代码不存在。PTIR-GS 根目录已确认含 `train.py`、`render.py`、`benchmark` 和追踪器目录；其 README 的 clone 示例写的是 `junkzhu/PTIR`，正式复现时需要核对实际仓库与版本。

以上“适合 / 不适合”的排序是基于输入条件和方法机制的适配判断，不是 Chaos Canyon 上的实测排名。当前已核查示例未提供该峡谷完整重光照的验证依据。

## 理论相关但暂不列作可直接运行基线

- [GaRe，ICCV 2025](https://baihyyut.github.io/GaRe/)：显式讨论太阳、天空和间接光，并用追踪生成新阴影，方向非常相关。但官网代码按钮仍标注 **Code: coming soon**；其公开 `BaihyYut/GaRe` 仓库根目录仅有 `.gitignore`、`index.html`、`static`，是项目页面。
- [OSDR-GS，IJCAI 2025](https://www.ijcai.org/proceedings/2025/111)：太阳 / 天空分开建模，带可见性驱动阴影；论文还包含固定照明 Mip-NeRF 360 实验。此次未核实可运行的官方代码，不写成“已开源可复现”。
- [Neuralux，Computers & Graphics 2025](https://malfonsoarquimea.github.io/marioalfonsoarsuaga/index_neuralux.html)：专门面向单一光照的户外多视图分解，再部分训练 GS 输出去光照外观，数据设定很相关。作者页面资源列出论文 / BibTeX，此次未核实完整公开实现。
- [GS-ID，ICCV 2025](https://kangdu.top/gsid/)：材质扩散先验与自适应光照模型值得参考。但官网 Code 链接 `https://github.com/dukang/GS-ID` 此次核查返回 404；不能把搜索缓存中的仓库页面当成当前可用实现。

## 三条可实施路线

### 1. 逆渲染：以物理参数控制光照

输入标定 RGB、几何及法线先验，恢复反照率 / 粗糙度 / 原始照明，再换太阳或环境光。简化漫反射模型可写成：

`颜色 ≈ 反照率 / π ×（天空辐照度 + 太阳可见性 × 太阳强度 × max(法线·太阳方向, 0)）`

其中太阳可见性决定投射阴影。真实岩石还涉及粗糙反射、间接光；雪和水也不应全部强制按普通漫反射处理。GS-IR / R3DG / PTIR-GS 各自对这些项的近似和代价不同。

现有带阴影 RGB / SH 不等于反照率。直接将原 RGB 再乘一次新的明暗项，会把旧阴影一起保留，产生重复阴影；必须处理旧照明与材质的分离。

### 2. 地形代理 + GS：先验证太阳与山体遮挡

可先在 DEM 自己的坐标系内建立低模、法线和太阳 / 天空光照，得到固定相机下的阴影参考。这一步可以先用均匀材质隔离几何遮挡问题，**仅验证地形照明控制，不是完成 GS 重光照**。

之后在几何配准通过的区域，将可见性 / 法线与 GS 或延迟着色结合；外观仍需去除原始光照。这样可以避免最初就为全部 1669 万高斯做高成本光线追踪。

对于低太阳角度，测区外山脊也可能向测区内投影。当前约 1 km × 0.5 km 的局部数据未必包含全部遮挡物，建议评估扩展范围的 DEM 作为背景遮挡几何。此建议来自光照可见性机制，并非已经验证本场景所有阴影来源。

### 3. 生成式编辑：优先获得天气 / 时段视觉效果

[IC-Light](https://github.com/lllyasviel/IC-Light) 有公开图像重光照模型，但主要接口输入前景图，不是山谷多视图重光照系统。逐张处理会有颜色、岩石纹理和阴影不一致风险；其名称里的 consistent light 也不是本场景三维一致性的保证。

已有 [EGSR 2024 扩散 + 3DGS 框架](https://github.com/graphdeco-inria/gaussian-splatting-relighting) 先生成多光照图像，再训练可调光照的场景，证明这类流程可行；但作者 README 明确只期望其现有单图网络在室内表现良好，不能直接外推到高山峡谷。

在本项目中可借用 IDU 框架试验：固定相机 / 几何，加入统一的世界坐标光照条件，以深度、法线、参考视图约束编辑，再回写三维外观。需要把它标为生成式编辑分支，不将其阴影当成物理真值。

## 建议的第一轮验证

1. 选择重建较完整、包含坡面与阴影的约 100–200 m 子区，取 64–128 张重叠图；先排除近距离人工物、明显模糊和遮挡图。保留本轮原划分记录，不把质量筛选后的指标与旧 85 张均值直接混比。
2. 先运行一个官方小样例验证 GS-IR 环境，再适配该子区。建议限制初始及最终点预算，先在约 50–150 万高斯量级测资源；这是预实验预算建议，不是经过本场景验证的容量上限。
3. 第一轮固定 / 强约束几何与相机，验证恢复原照明，以及改变太阳左右入射方向、15° / 30° / 60° 高度、强度和天空光比例的效果。需要区分 PBR 材质阶段训练与原 GS 的普通外观优化。
4. 输出颜色、反照率、法线、太阳可见性 / 阴影、深度，并用原有俯视及水平环绕轨迹检查。观察阴影是否随方向移动、岩石边界是否稳定、跨视角是否一致。
5. 原照明的留出图可以算 PSNR / SSIM / LPIPS；目标新照明没有真实照片时，不用原照明照片的 PSNR 给新光照排名。DEM 影子只作几何参考，不能宣称为独立真实光照真值。
6. 小范围通过后，再决定扩展 GS-IR、引入 R3DG 的可见性方案，或转向 PTIR-GS；不预先承诺全测区实时重光照或整场显存 / 时间。

## 论文与官方资源

- [GS-IR 作者项目页](https://lzhnb.github.io/project-pages/gs-ir.html) / [代码](https://github.com/lzhnb/GS-IR)
- [Relightable3DGaussian](https://github.com/NJU-3DV/Relightable3DGaussian) / [ECCV 论文](https://arxiv.org/abs/2311.16043)
- [LumiGauss 项目页](https://lumigauss.github.io/) / [代码](https://github.com/joaxkal/lumigauss)
- [R3GW 论文，含阴影限制](https://arxiv.org/html/2603.02801v1) / [代码](https://github.com/fraunhoferhhi/R3GW)
- [PTIR-GS 论文](https://arxiv.org/abs/2606.09606) / [代码](https://github.com/junkzhu/PTIR-GS)
- [GaRe 论文](https://arxiv.org/html/2507.20512v1) / [项目页](https://baihyyut.github.io/GaRe/)
- [OSDR-GS 正式论文](https://www.ijcai.org/proceedings/2025/0111.pdf)
- [Neuralux 作者项目页](https://malfonsoarquimea.github.io/marioalfonsoarsuaga/index_neuralux.html)
- [GS-ID 作者项目页](https://kangdu.top/gsid/)
- [IC-Light 官方仓库](https://github.com/lllyasviel/IC-Light)
- [扩散式场景重光照，EGSR 2024](https://repo-sam.inria.fr/fungraph/generative-radiance-field-relighting/) / [官方实现及室内适用范围说明](https://github.com/graphdeco-inria/gaussian-splatting-relighting)
