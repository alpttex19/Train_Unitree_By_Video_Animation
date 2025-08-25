## 环境安装与模型下载
首先根据INSTALL.md安装PBHC的依赖项。

## 使用方法

1. 通过GVHMR获取视频中的动作数据，一般为.pt文件。

2. 通过gvhmr_to_npz_converter.py程序将.pt文件转换为npz文件。附带一些坐标转换等
```bash
python humanoidverse/gvhmr_to_npz_converter.py --input_path <input.pt> --output_path <output.npz>
``` 
3. 将生成的npz文件放入`smpl_retarget/motion_data/video_motion/`目录下。

4. cd 到`smpl_retarget/`目录。
- mink_retarget:
```bash
python mink_retarget/convert_fit_motion.py motion_data/
```
- phc_retarget:
```bash
python phc_retarget/fit_smpl_motion.py robot=unitree_g1_29dof_anneal_23dof +motion=motion_data/
``` 
4. 生成的动作数据将保存在`smpl_retarget/retargeted_motion_data`目录下。

5. 可视化方法：
```bash
python robot_motion_process/vis_rr.py --filepath=smpl_retarget/retargeted_motion_data/mink/jumping.pkl
```


5. 训练的话，运行以下指令：
```bash
python humanoidverse/train_agent.py \
+simulator=isaacgym +exp=motion_tracking +terrain=terrain_locomotion_plane \
project_name=MotionTracking num_envs=128 \
+obs=motion_tracking/main \
+robot=g1/g1_23dof_lock_wrist \
+domain_rand=main \
+rewards=motion_tracking/main \
experiment_name=debug \
robot.motion.motion_file="smpl_retarget/retargeted_motion_data/mink/jumping.pkl " \
seed=1 \
+device=cuda:0
```