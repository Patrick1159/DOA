# SCOT 工程现状与优化清单

> 定位：当前仓库是 demo 级的开发起点，不是新版 SCOT 的实现。本文记录代码现状、与新版 SCOT 的差距、问题清单和优化方向，供工程线逐项处理。
> 基线分支：`real_world_exp`（`d7331f7`，2026-06-14，= `develop` + 1 个提交）。`main`（`79aaa40`，2026-03-16）更旧，下文标注了两者的差别。
> 阅读日期：2026-11-06。**只读了代码，没有编译或运行**；行号以 `real_world_exp` 为准，标"main"的除外。
> 方法背景：`SCOT_re/reviews/n1_method_design.md`、`SCOT_re/lit/synthesis.md`。

---

## 0. 新版 SCOT 对工程的要求（对齐目标）

| 要求 | 用途 |
|---|---|
| R1 输出完整、语义正确的状态协方差（含位置–速度交叉项） | 1 级方法（关联感知的协方差）、NEES 评估 |
| R2 输出关联歧义信号：最优与次优代价差、门控候选数、外观区分度、纯预测时长 | 1 级 / 2 级方法的输入 |
| R3 可选输出多个关联假设（K-best 分配，带权重） | 2 级方法 |
| R4 状态发布不被 FastSAM 阻塞；FastSAM 结果异步回写尺寸 | 论文的非阻塞叙述、延迟对比 |
| R5 规划器（T-MPC）读取 R1/R3 并正确传播不确定性 | 闭环实验 |
| R6 评估工具：IDF1、状态覆盖率、预测误差、按事件分组的 NEES/NIS、闭环碰撞/冻结/绕行、各模块延迟 | 全部实验 |
| R7 可复现：一份配置 + 一个 tag 能复现论文里的每个数字 | 回应 R10-3（无代码数据）；新版结果必须和代码一致 |
| R8 同一接口能接到 DODT、FAPP 的跟踪器上 | 普适性实验 |

---

## 1. 现状数据流（real_world_exp）

```
深度图 ─► umap_extract（U-depth 检测 → 3D 框）
              │ /umap/3D_bounding_boxes
              ▼
          coarse_match（KF #1：3D IoU + 距离，Munkres，动态判别）
              │ /tracker/dynamic_obstacles（KF #1 的状态位置；未匹配动态航迹发预测位置，observed=false）
       ┌──────┴──────┐
       ▼             ▼
  para_samnode   para_clipnode
  （mask）        （CLIP 特征，逐 ROI 推理）
       └──────┬──────┘
              ▼
      para_aggregate（默认 ApproximateTimeSynchronizer 等 SAM+CLIP；
                      passthrough_sam=true 时由 CLIP 触发，不等 SAM）
              │ /model_output/obstacles
              ▼
      detailed_match / rematch（KF #2：CLIP 余弦 + 3D IoU + 距离，硬门控，Munkres）
              │ /rematch/tracker_details（id、位置、速度、尺寸、confidence、σ²xx/yy/vxvx/vyvy）
              ▼
      mpc_nav/doa_to_obstacles.py → mpc_nav/mpc_node.py   ← 不在本仓库
```

---

## 2. 问题清单

优先级是建议：P0 = 不修就做不了新版 SCOT 的实验或会得出错误结论；P1 = 影响结果可信度或论文叙述一致性；P2 = 性能和工程质量。

### 2.1 正确性（影响状态估计和协方差）

| ID | 问题 | 现状 / 位置 | 建议 | 验收 | 优先级 |
|---|---|---|---|---|---|
| C1 | 过程噪声 Q=0.01·I，不随 dt 缩放，不是匀速模型形式；R=0.1·I，深度和横向相同 | `include/umap/ObstacleTracker.cpp`（`initializeKalmanFilter`，Q/R/P 三行） | Q 用 CV 离散白噪声加速度模型 Q(dt, σa)；R 按深度设置（RealSense 深度误差约随 z² 增长） | 静止/匀速目标上 NEES 落在 χ² 置信区间内 | P0 |
| C2 | 协方差只导出对角线，消息注释称"A、H、P 都是对角阵，不产生交叉项"——不对：CV 模型的 A 在同一轴上耦合位置和速度，P_x,vx ≠ 0 | `msg/TrackerDetail.msg` 注释；`src/detailed_matcher.cpp:398-404` | 导出每个平面轴的 2×2 位置–速度块（或完整 4×4 平面块）；MPC 端按 σ²(k)=σxx+2kΔt·σxv+(kΔt)²σvv+过程噪声项传播 | 与蒙特卡洛传播对比误差 < 5% | P0 |
| C3 | rematch 不使用 `observed`：coarse 对未匹配航迹发布的预测位置被当作真实观测送进 KF #2 | coarse 端已设置 `observed`（`src/coarse_match_visualization.cpp:311, 381`）；rematch 侧无引用 | rematch 对 `observed=false` 只做预测、不做更新 | 遮挡期间 KF #2 协方差单调增大 | P0 |
| C4 | 两级 KF 串联：KF #1 的滤波输出作为 KF #2 的观测，观测噪声相关、被重复平滑 | 数据流见第 1 节 | 合并为单一 KF（coarse 只做候选筛选，rematch 用原始检测更新），或 coarse 直接传原始量测 | 速度响应延迟降低；NEES 不再系统性偏低 | P0 |
| C5 | 关联前不预测：已匹配航迹的代价用上一帧后验位置 | `src/detailed_matcher.cpp:36`（`getState().position`）；coarse 同理 | 每帧先对全部航迹 predict 到当前时间戳，再算代价 | 快速目标的门控失败率下降 | P1 |
| C6 | 时间戳用 `ros::Time::now()` 而不是传感器 stamp | coarse/rematch 的 `matchAndUpdate`、publish | 统一用观测的 header.stamp；发布时带上观测时间 | 实机上处理延迟不再计入运动 | P1 |
| C7 | 描述子每次直接替换 | `ObstacleTracker.cpp`（`updateWithFeature`） | 改成 EMA 或按质量门控更新，做成可配置项，作为消融 | 和原方案的身份切换数对比 | P2（同时是审稿意见 R11-6） |
| C8 | 尺寸更新会引起错配（代码注释："这是一切错误匹配的根源"） | `ObstacleTracker.cpp`（`updateWithFeature` 末尾 TODO） | 尺寸单独滤波，不直接用单帧观测覆盖 | 错配率下降 | P1 |
| C9 | 新航迹速度热启动用前两次观测差分 | `ObstacleTracker.cpp:136-147, 206-208` | 保留，但热启动时速度方差要相应设大，否则协方差过度自信 | 新生航迹的 NEES | P1 |

`main` 上还有一个已在 `real_world_exp` 修复的问题：`init()` 构造了初始状态却没有传给 KF，滤波器从原点开始（`main: ObstacleTracker.cpp:72-77`）。如果论文的部分数据来自 `main` 时期的代码，相关速度结果需要重跑。

### 2.2 与论文叙述的一致性

| ID | 论文写法 | 代码现状 | 建议 | 优先级 |
|---|---|---|---|---|
| A1 | FastSAM 用框提示得到 mask，反投影后细化横向尺寸 | SAM 节点只生成 mask，质心和尺寸原样透传；mask 用于动态点云，不回写跟踪器尺寸 | 实现异步尺寸回写（R4），或在新稿中删除这一描述 | P1 |
| A2 | 非阻塞：状态先发布 | 默认模式下 aggregator 等 SAM+CLIP 同步；`passthrough_sam=true` 才是 CLIP 触发 | 新版明确用哪种模式出结果，并在 launch 里固定；最好让 rematch 直接订阅 CLIP，不经过 aggregator | P1 |
| A3 | Table I 参数 | `config/simulation.yaml` 等各份配置都和 Table I 不同（例如相似度阈值 0.45、权重 0.6、距离阈值 1.0） | 新版建立唯一的"论文配置"文件，加参数敏感性脚本 | P1 |
| A4 | Algorithm 1 先 Predict 再关联 | 见 C5 | 同 C5 | P1 |
| A5 | 评估：IDF1、覆盖率、预测 RMSE | 仓库内只有位置 RMSE（`scripts/benchmark_utils/calculate_indicator.py`） | 补齐评估工具（R6） | P0 |

### 2.3 性能

| ID | 问题 | 位置 | 建议 |
|---|---|---|---|
| P1 | CLIP 逐 ROI 串行推理，耗时随候选数线性增长（论文测得约 3.4 ms/候选） | `scripts/clip_backend.py`（`for i, box_id in enumerate(box_ids)`） | 批量推理（一次 forward 处理全部 ROI）；FP16；考虑 TensorRT |
| P2 | mask 用 `flatten().tolist()` 转 Python 列表塞进 ROS 消息（640×480 约 30 万元素） | `scripts/clip_ros_node.py:176`、SAM 发布处 | 直接用 `numpy.tobytes()` 填 `data`；只传框内 mask 或改用压缩图像/RLE |
| P3 | 每个检测都附带整幅 `sensor_msgs/Image` mask，在 coarse→SAM→CLIP→aggregator 之间多次复制 | `msg/Obstacles.msg`、`msg/BoundingBoxes3D.msg` | mask 只在需要的节点生成，或改为共享内存/nodelet |
| P4 | 代价矩阵双重循环里反复调用 `getState()`，每次复制整段 `history_pos` | `src/detailed_matcher.cpp:36`，coarse 同理 | 循环外取一次状态；`getState()` 不返回历史，或返回 const 引用 |
| P5 | 热路径上大量 `ROS_INFO`（每个航迹–检测对每帧一条） | coarse 约 29 处、rematch 约 39 处（main 统计） | 改为 `ROS_DEBUG_NAMED` 或节流 |
| P6 | Python 节点之间靠 ApproximateTimeSynchronizer 和多次序列化串联 | aggregator | 合并 SAM/CLIP 为一个 GPU 进程，或用 nodelet/共享内存 |
| P7 | 历史用 `vector::erase(begin())` | `ObstacleTracker.cpp` | 换 `std::deque` 或环形缓冲（影响小） |

建议先做端到端延迟剖析（已有 `RematchStatistics` 和 `rematch_profiler_live.py` 可以复用），再按实际热点排序。

### 2.4 可复现与工程质量

| ID | 问题 | 建议 |
|---|---|---|
| E1 | `mpc_nav`（适配器 + MPC）和 `my_tb3_description`（Gazebo 场景、`dync_obs.launch`）不在仓库 | 并入仓库或作为子模块；论文写的是 T-MPC，需确认 `mpc_nav/mpc_node.py` 的对应关系 |
| E2 | 写死的路径：`main: scripts/para_aggregate.py:1` shebang（`/home/patrick/miniconda3/...`）、`launch/para_main.launch:3`（`/home/cius/...`） | 改成 `#!/usr/bin/env python3` 和 `$(find umap)` |
| E3 | 没有单元测试 | 至少为 KF（一致性）、代价矩阵、关联、协方差导出写测试 |
| E4 | 分支多且分叉（main、develop、real_exp、real_world_exp） | 以 `real_world_exp` 为基线新开 `scot-v2`，旧分支冻结 |
| E5 | 模型权重获取方式未记录 | 写进 Dockerfile 或下载脚本，固定版本 |
| E6 | 配置散落多份 yaml，参数含义未文档化（审稿意见 R2-1） | 一份参数表，与论文 Table I 一一对应 |

---

## 3. Docker（Ubuntu 22.04 工作站）

- 基础镜像：`osrf/ros:noetic-desktop-full`（focal）。宿主机 22.04 不影响容器内 20.04。
- GPU：宿主机装 nvidia-container-toolkit，`docker run --gpus all`；镜像内 PyTorch 的 CUDA 版本要和宿主机驱动兼容。
- 显示：`-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix`，宿主机 `xhost +local:docker`；批量实验可以跑无头 Gazebo（`gui:=false`）并录包。
- 依赖：
  - ROS 包：`ros-noetic-cv-bridge`、`image-transport`、`tf2-ros`、`pcl-ros`、`vision-msgs`、`message-filters`；
  - Python：torch/torchvision、opencv、FastSAM（ultralytics）、CLIP；
  - 先补齐 E1 中缺的两个包。
- 建议目录：`docker/Dockerfile`、`docker/run.sh`（挂载代码和数据目录）、`docker/download_weights.sh`。
- 批量仿真：同一镜像里用脚本循环跑不同场景、不同随机种子，结果写到挂载目录，服务闭环统计和重复试验。

---

## 4. 建议的推进顺序

1. **建基线**：从 `real_world_exp` 开 `scot-v2`；补齐 `mpc_nav`、`my_tb3_description`；Docker 能一键跑起 `simulation_dync.launch`。
2. **修状态估计（P0）**：C1–C4，加 KF 一致性单元测试；用仿真真值做第一次 NEES 检查。只有修完这一步，"关联导致协方差过度自信"的实验才有意义。
3. **改接口**：C2 的协方差块 + R2 的歧义信号进 `TrackerDetail`；MPC 端正确传播。
4. **评估工具（A5/R6）**：IDF1、覆盖率、按事件分组的 NEES、闭环指标、延迟。
5. **非阻塞与性能**：A1/A2、P1–P6。
6. **方法实现**：1 级（关联感知协方差）、2 级（K-best 假设 + T-MPC 场景约束）。
7. **普适性**：接口接到 DODT/FAPP 跟踪器。

---

## 5. 待确认

- 论文 v1 的结果分别来自哪个分支和配置（尤其非阻塞版本和 65/196 ms 的延迟测量）。
- `mpc_nav/mpc_node.py` 是不是 T-MPC 的实现，还是另一个 MPC。
- 真机实验（NOKOV 动捕）的数据和评估脚本在哪里。
