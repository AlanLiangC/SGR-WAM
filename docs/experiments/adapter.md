# 投币原型的接入检查

下文保留投币原型的历史核验范围。新模型入口见[多任务训练与验证](../training.md)，适配器默认数据处理与训练已经切换到独立模型。复现原型脚本时设置 `SGR_LEGACY=1`。

检查对象是 [XPolicyLab/policy/SGR_WAM](../../../RoboDojo_AL/XPolicyLab/policy/SGR_WAM/README.md)，对应当前机器的 `RoboDojo_AL` 和相邻的 `SGR-WAM`。结果按仓库的 `xpolicylab-adapter-check` 检查项记录。

1. ✅ 文件完整。11 个要求文件齐全，包含数据、训练和环境入口。
2. ✅ `deploy.yml` 含十个必需键，目录名与 `policy_name` 一致，协议为 `ws`。`decision` 和 `intervention` 有说明。
3. ✅ `ModelTemplate` 六个方法均覆盖。用适配器目录的 `parents[2]` 定位基准仓库，用公共解析器寻找检查点。`arx_x5.yml` 指向 `dual_x5`，两处机器人的维度均为两臂各 6 个关节和 1 个夹爪，实际训练也检查两套查询结果。非连续批索引、槽顺序、单独推进和回合重置均通过测试。
4. ✅ 离线示范读取只用 `decode_image_bit`，在线模型直接用解码好的 RGB。轨迹没有另行编码图像字节。示例视频脚本只在读取 MP4 后转换视频解码器输出的通道顺序。
5. ✅ `eval.sh` 的十个参数与参考入口一致。唯一差别是日志中的绝对检查点目录只保留末级名称。
6. ✅ 逐个执行脚本语法检查、Python 编译和仓库要求的静态检索。未发现私有维度表、独立图像解码器或模型端通道交换。
7. ✅ 原始和编码观测调试均到达 `[MAIN] eval finished`，日志无 Traceback。原生模拟器完成 [8 组在线作业](../../results/console.json)。该检查点只支持 `deposit_coin`，调试使用实际支持的任务。
8. ✅ 适配器 README 覆盖本地环境、数据、训练、评测、检查点与限制。从 `train.sh` 重新拟合的后果头与发布版 SHA-256 相同。
9. ⚠️ 未进行公开提交或榜单审核。本次是工作空间内的模型接入，未创建 PR，未上传权重。

## 复核命令

从 `RoboDojo_AL/XPolicyLab` 开始。

```bash
for f in policy/SGR_WAM/*.sh; do bash -n "$f" || exit 1; done
python -m py_compile policy/SGR_WAM/model.py policy/SGR_WAM/deploy.py
for k in policy_name protocol host port bench_name task_name env_cfg_type seed action_type eval_batch; do
  grep -q "^${k}:" policy/SGR_WAM/deploy.yml || echo "missing $k"
done
grep -rnE 'parents\[[123]\]|_robot_info\.json|env_cfg' policy/SGR_WAM/*.py
grep -rnE 'cv2\.imdecode|np\.frombuffer|Image\.open|cv2\.imencode|COLOR_BGR2RGB|COLOR_RGB2BGR|\.\.\., ::-1' policy/SGR_WAM/
cd policy/SGR_WAM
bash install.sh
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo deposit_coin coin arx_x5 joint 0 0 0 local local
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo deposit_coin coin arx_x5 joint 0 0 0 local local
SGR_LEGACY=1 bash process_data.sh RoboDojo reproduce arx_x5 joint 3 --out runs/repro_demos.npz
SGR_LEGACY=1 bash train.sh RoboDojo reproduce arx_x5 joint 0 0
cd ../../../../SGR-WAM
sha256sum checkpoints/{coin,RoboDojo-reproduce-arx_x5-joint-0}/world.safetensors
```

本地评测接入通过。**公开 PR 仍需准备**（needs fixes）。若以后独立提交，需将依赖的相邻项目、冻结控制器和环境做成可获取的依赖，说明权重获取方式，并按提交模板检查。需要时可另外整理发布包。
