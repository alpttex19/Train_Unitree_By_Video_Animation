#!/usr/bin/env python3
"""
GVHMR输出转换为NPZ格式的工具
"""

import torch
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as sRot


class GVHMRToNPZConverter:
    """
    将GVHMR输出转换为NPZ格式的转换器
    """

    def __init__(self):
        self.fps = 30  # 默认帧率
        # 可以自定义的变换欧拉角
        self.transform_euler = np.array([0, -np.pi / 2, 0])  # 默认绕Y轴旋转-90度

    def read_gvhmr_results(self, results_path):
        """
        读取GVHMR的hmr4d_results.pt文件

        Args:
            results_path: hmr4d_results.pt文件路径

        Returns:
            dict: GVHMR预测结果
        """

        print(f"读取GVHMR结果: {results_path}")
        results = torch.load(results_path, map_location="cpu")

        print("\n=== GVHMR Results 数据结构 ===")
        print(f"顶层键: {list(results.keys())}")

        # 分析每个组件
        for key, value in results.items():
            if isinstance(value, torch.Tensor):
                print(f"{key}: {value.shape} - {value.dtype}")
            elif isinstance(value, dict):
                print(f"{key}: dict")
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, torch.Tensor):
                        print(f"  {sub_key}: {sub_value.shape} - {sub_value.dtype}")
                    else:
                        print(f"  {sub_key}: {type(sub_value)}")
            else:
                print(f"{key}: {type(value)}")

        return results

    def set_transform_euler(self, euler_angles):
        """
        设置自定义的变换欧拉角

        Args:
            euler_angles: 欧拉角数组 [rx, ry, rz] (弧度)
        """
        self.transform_euler = np.array(euler_angles)
        print(f"设置变换欧拉角: {self.transform_euler}")

    def convert_coordinate_system(self, poses, transl, from_xdown_zfront=True):
        """
        坐标系转换：只对根节点和位移进行变换，身体姿态保持不变
        类似于recover_rot函数的实现方式

        Args:
            poses: 姿态参数 (L, 66)
            transl: 位移参数 (L, 3)
            from_xdown_zfront: 是否进行坐标系转换

        Returns:
            转换后的poses和transl
        """

        if not from_xdown_zfront:
            return poses, transl

        print("\n🔄 进行坐标系转换")
        print("只对根节点和位移进行变换，身体姿态保持不变")

        # 使用设定的变换欧拉角
        transform_rot = sRot.from_euler("xyz", self.transform_euler, degrees=False)

        print(f"变换欧拉角: {self.transform_euler}")
        print(f"变换矩阵:")
        print(transform_rot.as_matrix())

        # 转换位移 (类似recover_rot中的trans变换)
        transl_converted = transl.copy()
        transform_matrix = transform_rot.as_matrix()

        # 对每一帧的位移应用变换: trans = trans @ transform_matrix
        for i in range(transl.shape[0]):
            transl_converted[i] = transl[i] @ transform_matrix

        # 转换姿态参数
        poses_converted = poses.copy()

        # 获取逆变换（用于根节点转换）
        transform_inv = transform_rot.inv()

        # 只处理根节点（global_orient，前3个参数）
        for i in range(poses.shape[0]):
            # 只转换global_orient（前3个参数）
            current_global_orient = poses[i, :3]
            current_rot = sRot.from_rotvec(current_global_orient)

            # 应用逆变换（完全按照recover_rot的逻辑）
            original_global_rot = transform_inv * current_rot
            poses_converted[i, :3] = original_global_rot.as_rotvec()

            # body_pose（后63个参数）保持不变
            # poses_converted[i, 3:] = poses[i, 3:]  # 这行其实不需要，因为我们用的是copy()

        print(f"✓ 位移转换: {transl.shape} → {transl_converted.shape}")
        print(f"✓ 根节点转换: 只转换global_orient，body_pose保持不变")

        # 分析转换效果
        print(f"\n📊 转换效果分析:")
        print(f"原始坐标范围:")
        print(f"  X轴: [{transl[:, 0].min():.3f}, {transl[:, 0].max():.3f}]")
        print(f"  Y轴: [{transl[:, 1].min():.3f}, {transl[:, 1].max():.3f}]")
        print(f"  Z轴: [{transl[:, 2].min():.3f}, {transl[:, 2].max():.3f}]")

        print(f"转换后坐标范围:")
        print(f"  X轴: [{transl_converted[:, 0].min():.3f}, {transl_converted[:, 0].max():.3f}]")
        print(f"  Y轴: [{transl_converted[:, 1].min():.3f}, {transl_converted[:, 1].max():.3f}]")
        print(f"  Z轴: [{transl_converted[:, 2].min():.3f}, {transl_converted[:, 2].max():.3f}]")

        # 检查body_pose是否保持不变
        body_pose_unchanged = np.allclose(poses_converted[:, 3:], poses[:, 3:])
        print(f"body_pose保持不变: {body_pose_unchanged}")

        return poses_converted, transl_converted

    def extract_smpl_params(self, gvhmr_results, convert_coords=True):
        """
        从GVHMR结果中提取SMPL参数

        Args:
            gvhmr_results: read_gvhmr_results()的输出
            convert_coords: 是否进行坐标系转换

        Returns:
            dict: 标准SMPL参数格式
        """

        # 使用全局坐标系下的参数
        smpl_params = gvhmr_results["smpl_params_global"]

        # 提取参数
        global_orient = smpl_params["global_orient"]  # (L, 3)
        body_pose = smpl_params["body_pose"]  # (L, 63)
        betas = smpl_params["betas"]  # (L, 10) 或 (10,)
        transl = smpl_params["transl"]  # (L, 3)

        # 处理betas形状
        if len(betas.shape) == 2:
            betas = betas[0]  # 取第一帧的betas

        # 合并姿态参数 (L, 66)
        poses = torch.cat([global_orient, body_pose], dim=1)

        # 转换为numpy
        poses_np = poses.numpy()
        transl_np = transl.numpy()

        # 坐标系转换
        if convert_coords:
            poses_np, transl_np = self.convert_coordinate_system(poses_np, transl_np, from_xdown_zfront=True)

        # 转换为标准SMPL格式
        standard_smpl = {
            "poses": poses_np,  # (L, 66)
            "trans": transl_np,  # (L, 3)
            "betas": betas.numpy(),  # (10,)
            "gender": "neutral",
            "mocap_framerate": self.fps,
        }

        print(f"\n=== 提取的SMPL参数 ===")
        print(f"poses: {standard_smpl['poses'].shape}")
        print(f"trans: {standard_smpl['trans'].shape}")
        print(f"betas: {standard_smpl['betas'].shape}")
        print(f"帧率: {standard_smpl['mocap_framerate']}")

        return standard_smpl

    def convert_to_npz_format(self, gvhmr_results_path, output_path, video_name=None, convert_coords=True):
        """
        将GVHMR结果转换为NPZ格式

        Args:
            gvhmr_results_path: GVHMR输出文件路径
            output_path: 转换后的输出路径
            video_name: 视频名称（可选）
            convert_coords: 是否进行坐标系转换

        Returns:
            dict: NPZ格式的运动数据
        """

        # 读取GVHMR结果
        gvhmr_results = self.read_gvhmr_results(gvhmr_results_path)

        # 提取SMPL参数
        smpl_params = self.extract_smpl_params(gvhmr_results, convert_coords)

        # 如果没有指定视频名称，从路径中提取
        if video_name is None:
            video_name = Path(gvhmr_results_path).stem

        # 准备NPZ格式数据
        npz_data = {
            "poses": smpl_params["poses"],  # (L, 66)
            "trans": smpl_params["trans"],  # (L, 3)
            "betas": smpl_params["betas"],  # (10,)
            "gender": smpl_params["gender"],  # string
            "mocap_framerate": smpl_params["mocap_framerate"],  # int
            "video_name": video_name,  # string
            "coordinate_system": "x_front_z_up" if convert_coords else "x_down_z_front",  # 标记坐标系
        }

        # 保存为NPZ文件
        np.savez(output_path, **npz_data)
        print(f"\n已转换并保存到: {output_path}")
        print(f"坐标系: {'X前Z上' if convert_coords else 'X下Z前'}")

        return npz_data

    def batch_convert(self, input_dir, output_dir):
        """
        批量转换GVHMR结果

        Args:
            input_dir: 包含hmr4d_results.pt文件的目录
            output_dir: 输出目录
        """

        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 查找所有hmr4d_results.pt文件
        results_files = list(input_path.rglob("hmr4d_results.pt"))

        print(f"找到 {len(results_files)} 个GVHMR结果文件")

        for results_file in results_files:
            try:
                # 生成输出文件名
                relative_path = results_file.parent.relative_to(input_path)
                output_file = output_path / relative_path / "smpl_data.npz"
                output_file.parent.mkdir(parents=True, exist_ok=True)

                # 转换
                video_name = results_file.parent.name
                self.convert_to_npz_format(results_file, output_file, video_name)

                print(f"✓ 成功转换: {results_file}")

            except Exception as e:
                print(f"✗ 转换失败: {results_file}, 错误: {str(e)}")

    def verify_npz_format(self, npz_file):
        """
        验证NPZ格式的正确性

        Args:
            npz_file: NPZ格式的文件路径

        Returns:
            bool: 是否符合NPZ格式
        """

        try:
            data = np.load(npz_file, allow_pickle=True)

            required_keys = ["poses", "trans", "betas", "gender", "mocap_framerate"]

            print(f"\n=== 验证NPZ格式 ===")
            print(f"文件: {npz_file}")
            print(f"包含的键: {list(data.keys())}")

            for key in required_keys:
                if key not in data:
                    print(f"❌ 缺少键: {key}")
                    return False
                else:
                    value = data[key]
                    if isinstance(value, np.ndarray):
                        print(f"✓ {key}: {value.shape} - {value.dtype}")
                    else:
                        print(f"✓ {key}: {value}")

            print("✓ NPZ格式验证通过")
            return True

        except Exception as e:
            print(f"❌ 验证失败: {str(e)}")
            return False

    def load_npz_data(self, npz_file):
        """
        加载NPZ文件数据

        Args:
            npz_file: NPZ文件路径

        Returns:
            dict: 加载的数据
        """

        try:
            data = np.load(npz_file, allow_pickle=True)

            # 转换为字典格式
            loaded_data = {}
            for key in data.keys():
                loaded_data[key] = data[key]

            return loaded_data

        except Exception as e:
            print(f"❌ 加载NPZ文件失败: {str(e)}")
            return None


def main():
    """主函数示例"""
    import argparse

    parser = argparse.ArgumentParser(description="GVHMR到NPZ格式转换器")
    parser.add_argument(
        "--input", default="jumping.pt", type=str, required=False, help="输入的hmr4d_results.pt文件路径"
    )
    parser.add_argument("--output", default="jumping.npz", type=str, required=False, help="输出的NPZ格式文件路径")
    parser.add_argument("--video_name", default="dance_motion", type=str, help="视频名称（可选）")
    parser.add_argument("--euler_x", type=float, default=-1.5708, help="绕X轴旋转角度（弧度）")
    parser.add_argument("--euler_y", type=float, default=0, help="绕Y轴旋转角度（弧度，默认-π/2）")
    parser.add_argument("--euler_z", type=float, default=0, help="绕Z轴旋转角度（弧度）")
    parser.add_argument("--no_convert_coords", action="store_true", help="不进行坐标系转换（保持X下Z前）")
    parser.add_argument("--batch", action="store_true", help="批量转换模式")
    parser.add_argument("--verify", action="store_true", help="验证转换后的文件")

    args = parser.parse_args()

    # 创建转换器
    converter = GVHMRToNPZConverter()

    # 设置自定义欧拉角
    custom_euler = np.array([args.euler_x, args.euler_y, args.euler_z])
    converter.set_transform_euler(custom_euler)

    # 确定是否进行坐标系转换
    convert_coords = not args.no_convert_coords

    if args.batch:
        # 批量转换
        converter.batch_convert(args.input, args.output)
    else:
        # 单文件转换
        converter.convert_to_npz_format(args.input, args.output, args.video_name, convert_coords)

    # 验证转换结果
    if args.verify and not args.batch:
        converter.verify_npz_format(args.output)


if __name__ == "__main__":
    main()
