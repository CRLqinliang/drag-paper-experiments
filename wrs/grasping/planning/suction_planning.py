import math
import numpy as np
from scipy.spatial import cKDTree
import sys
sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm
import wrs.modeling.geometric_model as mgm
import wrs.grasping.grasp as gg
import wrs.grasping.planning.segmentation as seg


def plan_suction_grasps(suction,
                        obj_cmodel,
                        max_normal_bias_angle=math.radians(15),
                        min_contact_area=None,
                        min_dist_between_sampled_points=.005,
                        rotation_interval=math.radians(22.5),
                        toggle_dbg=False):
    """
    为吸盘末端执行器规划抓取候选姿态
    
    基本策略：
    1. 使用表面分割找到平坦区域
    2. 在每个平坦区域上采样接触点
    3. 对每个接触点，沿法向量生成多个旋转角度的吸附姿态
    4. 碰撞检测过滤不可行的姿态
    
    Args:
        suction: 吸盘末端执行器对象（SCTInterface子类，如MVFLN40）
        obj_cmodel: 物体碰撞模型
        max_normal_bias_angle: 表面分割时的最大法向量偏差角度（用于确定平坦区域）
        min_contact_area: 最小接触面积阈值（m²），小于此值的区域将被忽略
        min_dist_between_sampled_points: 采样点之间的最小距离
        rotation_interval: 绕法向量旋转的角度间隔
        toggle_dbg: 是否显示调试信息
        
    Returns:
        grasping.grasp.GraspCollection: 吸附姿态集合
        
    Author: Assistant & Qin
    Date: 2025-01-09
    """
    # 1. 表面分割：找到所有平坦区域
    seg_results = seg.overlapped_segmentation(obj_cmodel, 
                                             max_normal_bias_angle=max_normal_bias_angle)
    seg_nested_face_id_list, seg_nested_edge_list, seg_seed_face_id_list, seg_normal_list, seg_curvature_list = seg_results
    
    if toggle_dbg:
        print(f"找到 {len(seg_nested_face_id_list)} 个表面分割区域")
    
    # 2. 计算每个分割区域的面积，过滤太小的区域
    valid_segments = []
    for i, face_ids in enumerate(seg_nested_face_id_list):
        # 计算该区域的总面积
        segment_area = 0.0
        for face_id in face_ids:
            face_vertices = obj_cmodel.trm_mesh.vertices[obj_cmodel.trm_mesh.faces[face_id]]
            # 三角形面积 = 0.5 * |cross(v1-v0, v2-v0)|
            v0, v1, v2 = face_vertices
            segment_area += 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
        
        # 检查面积阈值
        if min_contact_area is None or segment_area >= min_contact_area:
            valid_segments.append({
                'index': i,
                'face_ids': face_ids,
                'normal': seg_normal_list[i],
                'area': segment_area,
                'curvature': seg_curvature_list[i]
            })
    
    if toggle_dbg:
        print(f"过滤后剩余 {len(valid_segments)} 个有效区域")
        for seg_info in valid_segments:
            print(f"  区域 {seg_info['index']}: 面积={seg_info['area']:.6f} m², 曲率={seg_info['curvature']:.4f}")
    
    # 3. 在每个有效区域上采样接触点
    grasp_collection = gg.GraspCollection(end_effector=suction)
    
    for seg_info in valid_segments:
        # 在该区域的三角面片上采样点
        segment_faces = obj_cmodel.trm_mesh.faces[seg_info['face_ids']]
        segment_vertices = obj_cmodel.trm_mesh.vertices
        
        # 采样点（使用泊松盘采样确保点之间的最小距离）
        contact_points = _sample_points_on_segment(
            segment_vertices, 
            segment_faces, 
            min_dist=min_dist_between_sampled_points
        )
        
        if toggle_dbg:
            print(f"  区域 {seg_info['index']}: 采样了 {len(contact_points)} 个接触点")
        
        # 4. 对每个接触点生成多个旋转角度的吸附姿态
        for contact_point in contact_points:
            contact_normal = seg_info['normal']
            
            # 生成不同旋转角度的姿态
            n_rotations = int(2 * math.pi / rotation_interval)
            for rot_idx in range(n_rotations):
                rotation_angle = rot_idx * rotation_interval
                
                # 构建吸附姿态的旋转矩阵
                # 吸盘从外部接近物体，所以approaching_direction是表面法向量的反方向
                # Z轴：接近方向（-contact_normal，从外部指向物体）
                # 绕Z轴旋转rotation_angle
                approaching_direction = -contact_normal  # 注意：这里取反！
                
                # 选择一个垂直于接近方向的向量作为X轴
                if abs(approaching_direction[2]) < 0.9:
                    x_axis = np.cross(approaching_direction, np.array([0, 0, 1]))
                else:
                    x_axis = np.cross(approaching_direction, np.array([1, 0, 0]))
                x_axis = rm.unit_vector(x_axis)
                
                # 绕接近方向旋转
                rotmat_around_normal = rm.rotmat_from_axangle(approaching_direction, rotation_angle)
                x_axis_rotated = rotmat_around_normal @ x_axis
                y_axis = np.cross(approaching_direction, x_axis_rotated)
                
                # 构建旋转矩阵 [x, y, z]，z轴是接近方向
                action_center_rotmat = np.column_stack([x_axis_rotated, y_axis, approaching_direction])
                
                # 5. 碰撞检测
                # 注意：接触点在物体表面，但吸盘的acting_center需要稍微向外偏移
                # 否则吸盘本体会与物体碰撞
                # approaching_direction是从外向内（-contact_normal），所以向外偏移要减去approaching_direction
                # 即：acting_center_pos = contact_point - approaching_direction * offset
                offset_distance = 0.001  # 向外偏移1mm
                acting_center_pos = contact_point - approaching_direction * offset_distance
                
                # 使用 act_to_by_pose 设置吸盘到候选姿态（会自动处理acting_center到基坐标的转换）
                grasp = suction.act_to_by_pose(
                    acting_center_pos=acting_center_pos,
                    acting_center_rotmat=action_center_rotmat,
                    ee_values=None
                )
                
                # 检查碰撞
                is_collided = suction.is_mesh_collided(cmodel_list=[obj_cmodel], toggle_dbg=False)
                
                if not is_collided:
                    grasp_collection.append(grasp)
    
    if toggle_dbg:
        print(f"\n总共生成 {len(grasp_collection)} 个有效的吸附候选姿态")
    
    return grasp_collection


def _sample_points_on_segment(vertices, faces, min_dist=0.005):
    """
    在三角面片集合上采样点，确保点之间的最小距离
    
    使用简单的泊松盘采样策略
    
    Args:
        vertices: 顶点数组 (N, 3)
        faces: 面片索引数组 (M, 3)
        min_dist: 点之间的最小距离
        
    Returns:
        sampled_points: (K, 3) 采样点数组
    """
    sampled_points = []
    
    # 计算每个三角面片的中心和面积
    face_centers = []
    face_areas = []
    
    for face in faces:
        v0, v1, v2 = vertices[face]
        center = (v0 + v1 + v2) / 3.0
        area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
        
        face_centers.append(center)
        face_areas.append(area)
    
    face_centers = np.array(face_centers)
    face_areas = np.array(face_areas)
    
    if len(face_centers) == 0:
        return np.array([])
    
    # 根据面积加权采样面片
    total_area = np.sum(face_areas)
    if total_area == 0:
        return np.array([])
    
    face_probabilities = face_areas / total_area
    
    # 估计需要的采样点数量（基于总面积和最小距离）
    n_samples = max(1, int(total_area / (min_dist ** 2)))
    
    # 采样
    attempts = 0
    max_attempts = n_samples * 10  # 避免无限循环
    
    while len(sampled_points) < n_samples and attempts < max_attempts:
        attempts += 1
        
        # 根据面积加权选择一个面片
        face_idx = np.random.choice(len(faces), p=face_probabilities)
        face = faces[face_idx]
        
        # 在三角形内随机采样一个点（重心坐标）
        r1, r2 = np.random.random(2)
        if r1 + r2 > 1:
            r1, r2 = 1 - r1, 1 - r2
        r3 = 1 - r1 - r2
        
        v0, v1, v2 = vertices[face]
        sample_point = r1 * v0 + r2 * v1 + r3 * v2
        
        # 检查与已有点的距离
        if len(sampled_points) == 0:
            sampled_points.append(sample_point)
        else:
            distances = np.linalg.norm(np.array(sampled_points) - sample_point, axis=1)
            if np.min(distances) >= min_dist:
                sampled_points.append(sample_point)
    
    return np.array(sampled_points)


def show_suction_grasps(obj_cmodel, suction, grasp_collection, base, index=None):
    """
    可视化吸附候选姿态
    
    Args:
        obj_cmodel: 物体碰撞模型
        suction: 吸盘末端执行器
        grasp_collection: 吸附候选集合（GraspCollection对象或grasp列表）
        base: Panda3D世界对象
        index: 指定显示某个候选，None则显示全部
    """
    obj_cmodel.attach_to(base)
    
    # 兼容GraspCollection对象和列表
    if hasattr(grasp_collection, '_grasp_list'):
        grasp_list = grasp_collection._grasp_list
    else:
        grasp_list = grasp_collection
    
    if index is not None:
        # 显示单个候选
        grasp = grasp_list[index]
        suction.act_to_by_pose(
            acting_center_pos=grasp.ac_pos,
            acting_center_rotmat=grasp.ac_rotmat,
            ee_values=grasp.ee_values
        )
        suction.gen_meshmodel(toggle_tcp_frame=True, rgb=rm.const.gray, alpha=0.8).attach_to(base)
    else:
        # 显示所有候选
        print(f"正在显示 {len(grasp_list)} 个吸附候选...")
        for i, grasp in enumerate(grasp_list):
            suction.act_to_by_pose(
                acting_center_pos=grasp.ac_pos,
                acting_center_rotmat=grasp.ac_rotmat,
                ee_values=grasp.ee_values
            )
            # 每次都生成一个新的meshmodel并附加到场景
            suction.gen_meshmodel(toggle_tcp_frame=False, rgb=rm.const.gray, alpha=.9).attach_to(base)
            if (i + 1) % 10 == 0:
                print(f"  已显示 {i + 1}/{len(grasp_list)} 个候选")
        print(f"完成！共显示了 {len(grasp_list)} 个吸附候选")
    
    base.run()


def save_suction_grasps(grasp_collection, path):
    """保存吸附候选到文件"""
    grasp_collection.save_to_disk(path)


def load_suction_grasps(path):
    """从文件加载吸附候选"""
    import pickle
    with open(path, 'rb') as f:
        grasp_collection = pickle.load(f)
    return grasp_collection


def generate_suction_grasps_for_object(obj_path, suction,
                                       max_normal_bias_angle=15,
                                       min_contact_area=0.0001,
                                       rotation_interval=45,
                                       min_dist_between_sampled_points=0.01,
                                       max_grasps=None):
    """
    为单个物体生成吸附候选集（便捷函数）
    
    Args:
        obj_path: 物体STL文件路径
        suction: 吸盘末端执行器
        max_normal_bias_angle: 表面平坦度阈值（度）
        min_contact_area: 最小接触面积（m²）
        rotation_interval: 旋转间隔（度）
        min_dist_between_sampled_points: 采样点间距（m）
        max_grasps: 最大候选数量，如果为None则返回所有候选，否则随机采样max_grasps个
    
    Returns:
        grasp_collection: 吸附候选集，如果失败返回None
    """
    import wrs.modeling.collision_model as mcm
    
    # 加载物体
    obj_cmodel = mcm.CollisionModel(initor=obj_path, rgb=rm.const.steel_gray, alpha=1)
    if obj_cmodel is None:
        return None
    
    # 生成吸附候选
    grasp_collection = plan_suction_grasps(
        suction,
        obj_cmodel,
        max_normal_bias_angle=math.radians(max_normal_bias_angle),
        min_contact_area=min_contact_area,
        min_dist_between_sampled_points=min_dist_between_sampled_points,
        rotation_interval=math.radians(rotation_interval),
        toggle_dbg=True
    )
    
    # 如果指定了max_grasps，则随机采样
    if max_grasps is not None and len(grasp_collection) > max_grasps:
        index = np.random.choice(len(grasp_collection), max_grasps, replace=False)
        grasp_collection._grasp_list = [grasp_collection._grasp_list[i] for i in index]
    
    return grasp_collection


if __name__ == '__main__':
    import os
    import wrs.visualization.panda.world as wd
    import wrs.robot_sim.end_effectors.single_contact.suction.suction_cap.suction_cup_small as suction_cup_small
    import wrs.robot_sim.end_effectors.single_contact.suction.suction_cap.suction_cup_big as suction_cup_big
    import wrs.robot_sim.end_effectors.single_contact.suction.suction_cap.suction_cup_005 as suction_cup_005
    import wrs.modeling.collision_model as mcm

    # 创建可视化世界
    base = wd.World(cam_pos=[1.7, 1.7, 1.7], lookat_pos=[0, 0, .3])
    # mgm.gen_frame().attach_to(base)

    # 物体路径
    obj_path = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/extra_experimenets/extra_object_related/mesh/power_drill_simplified.stl"
    
    # 生成吸附候选
    suction = suction_cup_big.SuctionCupBig(enable_cc=True)
    grasp_collection = generate_suction_grasps_for_object(
        obj_path,
        suction,
        max_normal_bias_angle=15,
        min_contact_area=0.0001,
        rotation_interval=60,
        min_dist_between_sampled_points=0.01,
        max_grasps=200  # 随机采样200个候选用于显示
    )
    
    print(f"生成了 {len(grasp_collection)} 个吸附候选姿态")
    
    # 保存完整的候选集
    save_path = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/extra_experimenets/extra_object_related/grasp/data"
    save_suction_grasps(grasp_collection, os.path.join(save_path, f"power_drill_simplified_suction_big_grasps_{len(grasp_collection)}.pickle"))
    
    # 加载候选
    # grasp_collection = load_suction_grasps("bottle_suction_grasps.pickle")
    
    # 可视化
    obj_cmodel = mcm.CollisionModel(obj_path, rgb=rm.const.white, alpha=1)
    show_suction_grasps(obj_cmodel, suction, grasp_collection, base, index=None)
    

