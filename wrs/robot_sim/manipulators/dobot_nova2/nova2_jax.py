import os
import numpy as np
import sys
sys.path.append("/home/lqin/program/FoundationPose/wrs")
from panda3d.core import CollisionNode, CollisionBox, Point3, NodePath
import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
import wrs.robot_sim.manipulators.manipulator_interface as mi
import jax
import jax.numpy as jnp
from functools import partial


@jax.jit
def _compute_ik_jax(tgt_pos, tgt_rotmat, jnt_ranges, a2, a3, d1, d4, d5, d6):
    """
    JAX编译的IK核心计算函数
    返回所有8个可能的解
    """
    n = tgt_rotmat[:, 0]
    o = tgt_rotmat[:, 1]
    a = tgt_rotmat[:, 2]
    p = tgt_pos
    
    # 初始化q矩阵 (8个解, 6个关节)
    q = jnp.zeros((8, 6))
    
    # 计算第一个关节的值
    m1 = d6 * a[1] - p[1]
    n1 = d6 * a[0] - p[0]
    k = m1 ** 2 + n1 ** 2 - d4 ** 2
    # 处理数值误差
    k = jnp.where(jnp.logical_and(k >= -1e-8, k < 0), 0.0, k)
    
    # 计算q1的两组解
    sqrt_k = jnp.sqrt(jnp.maximum(k, 0))
    q1_base = jnp.arctan2(m1, n1)
    q1_sol1 = q1_base - jnp.arctan2(d4, sqrt_k)
    q1_sol2 = q1_base - jnp.arctan2(d4, -sqrt_k)
    
    # 填充q1值
    q = q.at[:4, 0].set(q1_sol1)
    q = q.at[4:, 0].set(q1_sol2)
    
    # 计算q5的值
    q5_values = jnp.zeros(8)
    for index in range(4):
        q1_val = q[2 * index + 1, 0]
        q5_temp = jnp.arccos(jnp.clip(a[0] * jnp.sin(q1_val) - a[1] * jnp.cos(q1_val), -1.0, 1.0))
        q5_values = q5_values.at[2 * index].set(q5_temp if index % 2 == 0 else -q5_temp)
        q5_values = q5_values.at[2 * index + 1].set(q5_temp if index % 2 == 0 else -q5_temp)
    q = q.at[:, 4].set(q5_values)
    
    # 向量化计算剩余关节值
    def compute_remaining_joints(i, q_array):
        q0 = q_array[i, 0]
        q4 = q_array[i, 4]
        
        # 计算q6
        m6 = n[0] * jnp.sin(q0) - n[1] * jnp.cos(q0)
        n6 = o[0] * jnp.sin(q0) - o[1] * jnp.cos(q0)
        q5 = jnp.arctan2(m6, n6) - jnp.arctan2(jnp.sin(q4), 0.0)
        
        # 计算m3和n3
        cos_q0 = jnp.cos(q0)
        sin_q0 = jnp.sin(q0)
        cos_q5 = jnp.cos(q5)
        sin_q5 = jnp.sin(q5)
        
        m3 = (d5 * (sin_q5 * (n[0] * cos_q0 + n[1] * sin_q0) + 
                    cos_q5 * (o[0] * cos_q0 + o[1] * sin_q0)) + 
              p[0] * cos_q0 + p[1] * sin_q0 - 
              d6 * (a[0] * cos_q0 + a[1] * sin_q0))
        
        n3 = p[2] - d1 - a[2] * d6 + d5 * (o[2] * cos_q5 + n[2] * sin_q5)
        
        # 计算k3和q3
        k3 = (m3 ** 2 + n3 ** 2 - a2 ** 2 - a3 ** 2) / (2 * a2 * a3)
        k3_clipped = jnp.clip(k3, -1.0, 1.0)
        
        # 处理边界情况
        q3 = jnp.where(jnp.abs(k3 - 1) <= 1e-6, 0.0,
                      jnp.where(jnp.abs(k3 + 1) <= 1e-6, jnp.pi,
                               jnp.arccos(k3_clipped)))
        
        # 根据index奇偶性调整q3符号
        q2_val = jnp.where(i % 2 == 0, q3, -q3)
        
        # 检查k3是否在有效范围内
        is_valid = jnp.logical_and(k3 >= -1.0 - 1e-6, k3 <= 1.0 + 1e-6)
        q2_val = jnp.where(is_valid, q2_val, jnp.nan)
        
        # 计算q2
        denominator = a2 ** 2 + a3 ** 2 + 2 * a2 * a3 * jnp.cos(q2_val)
        s2 = ((a3 * jnp.cos(q2_val) + a2) * n3 - a3 * jnp.sin(q2_val) * m3) / denominator
        c2 = (m3 + a3 * jnp.sin(q2_val) * s2) / (a3 * jnp.cos(q2_val) + a2)
        q1_val = jnp.arctan2(s2, c2)
        
        # 计算q4
        s234 = (-jnp.sin(q5) * (n[0] * cos_q0 + n[1] * sin_q0) - 
                jnp.cos(q5) * (o[0] * cos_q0 + o[1] * sin_q0))
        c234 = o[2] * cos_q5 + n[2] * sin_q5
        q3_val = jnp.arctan2(s234, c234) - q1_val - q2_val
        
        # 更新q_array
        q_array = q_array.at[i, 1].set(q1_val)
        q_array = q_array.at[i, 2].set(q2_val)
        q_array = q_array.at[i, 3].set(q3_val)
        q_array = q_array.at[i, 5].set(q5)
        
        return q_array
    
    # 使用fori_loop向量化计算所有8个解
    q = jax.lax.fori_loop(0, 8, compute_remaining_joints, q)
    
    # 调整角度以匹配nova2的DH参数
    q = q.at[:, 1].add(jnp.pi / 2)
    q = q.at[:, 3].add(jnp.pi / 2)
    q = q.at[:, 5].add(jnp.pi)
    
    # 将角度调整到关节范围内
    def adjust_to_range(q_array):
        for j in range(6):
            q_array = q_array.at[:, j].set(
                jnp.where(q_array[:, j] < jnt_ranges[j, 0], 
                         q_array[:, j] + 2 * jnp.pi, 
                         q_array[:, j])
            )
            q_array = q_array.at[:, j].set(
                jnp.where(q_array[:, j] >= jnt_ranges[j, 1], 
                         q_array[:, j] - 2 * jnp.pi, 
                         q_array[:, j])
            )
        return q_array
    
    q = adjust_to_range(q)
    
    return q


@jax.jit
def _filter_and_select_ik_jax(q, jnt_ranges, seed_jnt_values):
    """
    JAX编译的IK解过滤和选择函数
    """
    # 过滤掉含NaN的解
    valid_mask = ~jnp.isnan(q).any(axis=1)
    
    # 过滤掉超出关节范围的解
    range_mask = jnp.all(
        jnp.logical_and(q >= jnt_ranges[:, 0], q <= jnt_ranges[:, 1]), 
        axis=1
    )
    
    combined_mask = jnp.logical_and(valid_mask, range_mask)
    
    # 计算到seed的距离
    diff = seed_jnt_values - q
    diff = jnp.where(diff < -jnp.pi, diff + 2 * jnp.pi, diff)
    diff = jnp.where(diff > jnp.pi, diff - 2 * jnp.pi, diff)
    adjusted_q = seed_jnt_values - diff
    
    distances = jnp.linalg.norm(adjusted_q - seed_jnt_values, axis=1)
    # 将无效解的距离设为无穷大
    distances = jnp.where(combined_mask, distances, jnp.inf)
    
    return adjusted_q, distances, combined_mask


# 批量IK求解 - 使用vmap实现向量化
# vmap会自动将函数向量化到批次维度
_compute_ik_jax_batched = jax.vmap(_compute_ik_jax, in_axes=(0, 0, None, None, None, None, None, None, None))
_filter_and_select_ik_jax_batched = jax.vmap(_filter_and_select_ik_jax, in_axes=(0, None, 0))


class Nova2(mi.ManipulatorInterface):
    """
    Definition for Dobot Nova 2
    author: chen hao <chen960216@gmail.com>, 20230214osaka; weiwei20240611
    """

    def __init__(self, pos=np.zeros(3), rotmat=np.eye(3), ik_solver='a', name='nova2', enable_cc=True):
        super().__init__(pos=pos, rotmat=rotmat, home_conf=np.zeros(6), name=name, enable_cc=enable_cc)
        current_file_dir = os.path.dirname(__file__)
        # anchor
        self.jlc.anchor.lnk_list[0].cmodel = mcm.CollisionModel(
            initor=os.path.join(current_file_dir, "meshes", "base_link0.stl"), name="nova2_base",
            cdprim_type=mcm.const.CDPrimType.USER_DEFINED, userdef_cdprim_fn=self._base_cdprim)
        self.jlc.anchor.lnk_list[0].cmodel.rgba = np.array([.7, .7, .7, 1.0])
        # first joint and link
        self.jlc.jnts[0].loc_pos = np.array([.0, .0, .2234])
        self.jlc.jnts[0].loc_motion_ax = np.array([0, 0, 1])
        self.jlc.jnts[0].motion_range = np.array([-2*np.pi, 2*np.pi])
        self.jlc.jnts[0].lnk.cmodel = mcm.CollisionModel(
            initor=os.path.join(current_file_dir, "meshes", "j1.stl"), name="nova2_j1")
        self.jlc.jnts[0].lnk.cmodel.rgba = np.array([.7, .7, .7, 1.0])
        # second joint and link
        self.jlc.jnts[1].loc_pos = np.array([.0, .0, .0])
        self.jlc.jnts[1].loc_rotmat = rm.rotmat_from_euler(1.5708, 1.5708, 0)
        self.jlc.jnts[1].loc_motion_ax = np.array([0, 0, 1])
        self.jlc.jnts[1].motion_range = np.array([-np.pi, np.pi])
        self.jlc.jnts[1].lnk.cmodel = mcm.CollisionModel(
            initor=os.path.join(current_file_dir, "meshes", "j2.stl"), name="nova2_j2")
        self.jlc.jnts[1].lnk.cmodel.rgba = np.array([.7, .7, .7, 1.0])
        # third joint and link
        self.jlc.jnts[2].loc_pos = np.array([-.28, .0, .0])
        self.jlc.jnts[2].loc_motion_ax = np.array([0, 0, 1])
        self.jlc.jnts[2].motion_range = np.array([-2.72, 2.72])
        self.jlc.jnts[2].lnk.cmodel = mcm.CollisionModel(
            initor=os.path.join(current_file_dir, "meshes", "j3.stl"), name="nova2_j3")
        # fourth joint and link
        self.jlc.jnts[3].loc_pos = np.array([-0.22501, .0, 0.1175])
        self.jlc.jnts[3].loc_rotmat = rm.rotmat_from_euler(0, 0, -1.5708)
        self.jlc.jnts[3].loc_motion_ax = np.array([0, 0, 1])
        self.jlc.jnts[3].motion_range = np.array([-2 * np.pi, 2 * np.pi])
        self.jlc.jnts[3].lnk.cmodel = mcm.CollisionModel(
            initor=os.path.join(current_file_dir, "meshes", "j4.stl"), name="nova2_j4")
        self.jlc.jnts[3].lnk.cmodel.rgba = np.array([.7, .7, .7, 1.0])
        # fifth joint and link
        self.jlc.jnts[4].loc_pos = np.array([.0, -0.12, .0])
        self.jlc.jnts[4].loc_rotmat = rm.rotmat_from_euler(1.5708, .0, .0)
        self.jlc.jnts[4].loc_motion_ax = np.array([0, 0, 1])
        self.jlc.jnts[4].motion_range = np.array([-2 * np.pi, 2 * np.pi])
        self.jlc.jnts[4].lnk.cmodel = mcm.CollisionModel(
            initor=os.path.join(current_file_dir, "meshes", "j5.stl"), name="nova2_j5")
        self.jlc.jnts[4].lnk.cmodel.rgba = np.array([.7, .7, .7, 1.0])
        # sixth joint and link
        self.jlc.jnts[5].loc_pos = np.array([0., 0.088004, 0])
        self.jlc.jnts[5].loc_rotmat = rm.rotmat_from_euler(-1.5708, -np.pi, 0)
        self.jlc.jnts[5].loc_motion_ax = np.array([0, 0, 1])
        self.jlc.jnts[5].motion_range = np.array([-2 * np.pi, 2 * np.pi])
        self.jlc.jnts[5].lnk.cmodel = mcm.CollisionModel(
            initor=os.path.join(current_file_dir, "meshes", "j6.stl"), name="nova2_j6")
        self.jlc.finalize(ik_solver=ik_solver, identifier_str=name)
        # tcp
        self.loc_tcp_pos = np.array([0, 0, 0])
        self.loc_tcp_rotmat = np.eye(3)
        # set up cc
        if self.cc is not None:
            self.setup_cc()

    # self-defined collison model for the base link
    @staticmethod
    def _base_cdprim(name="auto", ex_radius=None):
        pdcnd = CollisionNode(name + "_cnode")
        collision_primitive_c0 = CollisionBox(Point3(-0.008, 0, 0.0375),
                                              x=.07 + ex_radius, y=.065 + ex_radius, z=0.0375 + ex_radius)
        pdcnd.addSolid(collision_primitive_c0)
        collision_primitive_c1 = CollisionBox(Point3(0, 0, .124),
                                              x=.043 + ex_radius, y=.043 + ex_radius, z=.049 + ex_radius)
        pdcnd.addSolid(collision_primitive_c1)
        cdprim = NodePath(name + "_cdprim")
        cdprim.attachNewNode(pdcnd)
        return cdprim

    def setup_cc(self):
        lb = self.cc.add_cce(self.jlc.anchor.lnk_list[0])
        l0 = self.cc.add_cce(self.jlc.jnts[0].lnk)
        l1 = self.cc.add_cce(self.jlc.jnts[1].lnk)
        l2 = self.cc.add_cce(self.jlc.jnts[2].lnk)
        l3 = self.cc.add_cce(self.jlc.jnts[3].lnk)
        l4 = self.cc.add_cce(self.jlc.jnts[4].lnk)
        l5 = self.cc.add_cce(self.jlc.jnts[5].lnk)
        from_list = [l3, l4, l5]
        into_list = [lb, l0]
        self.cc.set_cdpair_by_ids(from_list, into_list)

    def ik(self,
           tgt_pos: np.ndarray,
           tgt_rotmat: np.ndarray,
           seed_jnt_values=None,
           option="single",
           toggle_dbg=False):
        """
        使用JAX加速的IK求解器
        :param tgt_pos:
        :param tgt_rotmat:
        :param seed_jnt_values:
        :param option: "single", "multiple", None -> "single"
        :param toggle_dbg:
        :return:
        author: weiwei, liang qin
        date: 20240708, 20251022 (JAX加速版本)
        """
        # 默认参数
        option = "single" if option is None else option
        if seed_jnt_values is None:
            seed_jnt_values = self.home_conf
            
        # 计算相对位姿
        rel_pos, rel_rotmat = rm.rel_pose(self.jlc.pos, self.jlc.rotmat, tgt_pos, tgt_rotmat)
        
        # 目标位姿
        tgt_rotmat = rel_rotmat @ self.loc_tcp_rotmat.T
        tgt_pos = rel_pos - tgt_rotmat @ self.loc_tcp_pos
        
        # DH参数
        a2 = -0.280
        a3 = -0.22501
        d1 = 0.2234
        d4 = 0.1175
        d5 = 0.120
        d6 = 0.088004
        
        # 转换为JAX数组
        tgt_pos_jax = jnp.array(tgt_pos)
        tgt_rotmat_jax = jnp.array(tgt_rotmat)
        jnt_ranges_jax = jnp.array(self.jnt_ranges)
        seed_jnt_values_jax = jnp.array(seed_jnt_values)
        
        # 使用JAX编译的函数计算所有IK解
        q_jax = _compute_ik_jax(tgt_pos_jax, tgt_rotmat_jax, jnt_ranges_jax, 
                                a2, a3, d1, d4, d5, d6)
        
        # 使用JAX编译的函数过滤和选择解
        adjusted_q, distances, valid_mask = _filter_and_select_ik_jax(
            q_jax, jnt_ranges_jax, seed_jnt_values_jax
        )
        
        # 转回numpy
        adjusted_q_np = np.array(adjusted_q)
        distances_np = np.array(distances)
        valid_mask_np = np.array(valid_mask)
        
        # 检查是否有有效解
        if not np.any(valid_mask_np):
            return None
        
        # 根据option返回结果
        if option == "single":
            # 返回距离最近的解
            best_idx = np.argmin(distances_np)
            if np.isinf(distances_np[best_idx]):
                return None
            return adjusted_q_np[best_idx]
        elif option == "multiple":
            # 返回所有有效解，按距离排序
            valid_solutions = adjusted_q_np[valid_mask_np]
            valid_distances = distances_np[valid_mask_np]
            sorted_indices = np.argsort(valid_distances)
            return valid_solutions[sorted_indices]
        
        return None

    def ik_batch(self,
                 tgt_pos_batch: np.ndarray,
                 tgt_rotmat_batch: np.ndarray,
                 seed_jnt_values_batch=None,
                 option="single"):
        """
        批量IK求解 - 使用JAX的vmap加速，支持GPU
        
        :param tgt_pos_batch: shape (N, 3) - N个目标位置
        :param tgt_rotmat_batch: shape (N, 3, 3) - N个目标旋转矩阵
        :param seed_jnt_values_batch: shape (N, 6) - N个种子关节值，如果为None则使用home_conf
        :param option: "single" 或 "multiple"
        :return: 
            - 如果option="single": shape (N, 6) 的关节值数组，无解的行为NaN
            - 如果option="multiple": 列表，每个元素是该位姿的所有有效解
        
        示例：
            # 批量求解100个IK
            pos_batch = np.random.rand(100, 3)
            rotmat_batch = np.random.rand(100, 3, 3)
            results = arm.ik_batch(pos_batch, rotmat_batch)
        """
        batch_size = len(tgt_pos_batch)
        option = "single" if option is None else option
        
        # 处理seed_jnt_values
        if seed_jnt_values_batch is None:
            seed_jnt_values_batch = np.tile(self.home_conf, (batch_size, 1))
        
        # 预处理批量位姿
        rel_pos_batch = np.zeros((batch_size, 3))
        rel_rotmat_batch = np.zeros((batch_size, 3, 3))
        
        for i in range(batch_size):
            rel_pos, rel_rotmat = rm.rel_pose(
                self.jlc.pos, self.jlc.rotmat, 
                tgt_pos_batch[i], tgt_rotmat_batch[i]
            )
            tgt_rotmat = rel_rotmat @ self.loc_tcp_rotmat.T
            tgt_pos = rel_pos - tgt_rotmat @ self.loc_tcp_pos
            rel_pos_batch[i] = tgt_pos
            rel_rotmat_batch[i] = tgt_rotmat
        
        # DH参数
        a2 = -0.280
        a3 = -0.22501
        d1 = 0.2234
        d4 = 0.1175
        d5 = 0.120
        d6 = 0.088004
        
        # 转换为JAX数组
        tgt_pos_jax = jnp.array(rel_pos_batch)
        tgt_rotmat_jax = jnp.array(rel_rotmat_batch)
        jnt_ranges_jax = jnp.array(self.jnt_ranges)
        seed_jnt_values_jax = jnp.array(seed_jnt_values_batch)
        
        # 批量计算所有IK解
        q_jax_batch = _compute_ik_jax_batched(
            tgt_pos_jax, tgt_rotmat_jax, jnt_ranges_jax,
            a2, a3, d1, d4, d5, d6
        )  # shape: (N, 8, 6)
        
        # 批量过滤和选择解
        adjusted_q_batch, distances_batch, valid_mask_batch = _filter_and_select_ik_jax_batched(
            q_jax_batch, jnt_ranges_jax, seed_jnt_values_jax
        )  # shapes: (N, 8, 6), (N, 8), (N, 8)
        
        # 转回numpy
        adjusted_q_np = np.array(adjusted_q_batch)
        distances_np = np.array(distances_batch)
        valid_mask_np = np.array(valid_mask_batch)
        
        if option == "single":
            # 返回每个位姿的最佳解
            results = np.full((batch_size, 6), np.nan)
            for i in range(batch_size):
                if np.any(valid_mask_np[i]):
                    best_idx = np.argmin(distances_np[i])
                    if not np.isinf(distances_np[i, best_idx]):
                        results[i] = adjusted_q_np[i, best_idx]
            return results
            
        elif option == "multiple":
            # 返回每个位姿的所有有效解
            results = []
            for i in range(batch_size):
                if np.any(valid_mask_np[i]):
                    valid_solutions = adjusted_q_np[i][valid_mask_np[i]]
                    valid_distances = distances_np[i][valid_mask_np[i]]
                    sorted_indices = np.argsort(valid_distances)
                    results.append(valid_solutions[sorted_indices])
                else:
                    results.append(None)
            return results


def connect_robot():
    try:
        ip = "192.168.5.100"
        dashboard_p = 29999
        move_p = 30003
        feed_p = 30004
        print("正在建立连接...")
        dashboard = DobotApiDashboard(ip, dashboard_p)
        move = DobotApiMove(ip, move_p)
        feed = DobotApi(ip, feed_p)
        print(">.<连接成功>!<")
        return dashboard, move, feed
    except Exception as e:
        print(":(连接失败:(")
        raise e
    
def get_rbtx_jnt_values(robot_x):
        return_str = robot_x.GetAngle()
        # 解析格式为 "ErrorID,{J1,J2,J3,J4,J5,J6},GetAngle();" 的字符串
        bracket_content = return_str.split('{')[1].split('}')[0]
        # 分割并转换为浮点数
        jnt_values = [float(i) for i in bracket_content.split(',')]
        return jnt_values
    
if __name__ == '__main__':
    import time
    import wrs.visualization.panda.world as wd

    from wrs.HuGroup_Qin.driver.robot_driver.dobot_api import DobotApiDashboard
    from wrs.HuGroup_Qin.driver.robot_driver.dobot_api import DobotApiMove
    from wrs.HuGroup_Qin.driver.robot_driver.dobot_api import DobotApi
    rbtx = DobotApiDashboard("192.168.5.100", 29999)

    base = wd.World(cam_pos=[2, 0, 1], lookat_pos=[0, 0, 0])
    mcm.mgm.gen_frame().attach_to(base)
    arm = Nova2(ik_solver='a', enable_cc=True)


    jnt_values = get_rbtx_jnt_values(rbtx)
    jnt_values = np.array(jnt_values) * np.pi / 180
    print("current jnt_values: ", jnt_values)

    arm.goto_given_conf(jnt_values)
    arm.gen_meshmodel(alpha=1).attach_to(base)
    tgt_pos, tgt_rotmat = arm.fk(jnt_values)
    mcm.mgm.gen_frame(pos=tgt_pos, rotmat=tgt_rotmat, ax_length=0.1).attach_to(base)
    tic = time.time()
    option = 'multiple'
    jv_list = arm.ik(tgt_pos=tgt_pos, tgt_rotmat=tgt_rotmat, seed_jnt_values=jnt_values, option=option)
    toc = time.time()
    print(toc - tic)
    if jv_list is not None:
        if option == 'multiple':
            for jnt_value in jv_list:
                arm.goto_given_conf(jnt_values=jnt_value)
                arm_mesh = arm.gen_meshmodel(alpha=.3)
                arm_mesh.attach_to(base)
            print("ik solutions (in degrees): ", [list(np.array(jv) * 180 / np.pi) for jv in jv_list])
        else:
            print("ik solution (in degrees): ", list(np.array(jv_list) * 180 / np.pi))
            arm.goto_given_conf(jv_list)
            arm_mesh = arm.gen_meshmodel(alpha=.3)
            arm_mesh.attach_to(base)

    # arm.gen_meshmodel().attach_to(base)
    base.run()


    random_conf = arm.rand_conf()
    tgt_pos, tgt_rotmat = arm.fk(random_conf)
    mcm.mgm.gen_frame(pos=tgt_pos, rotmat=tgt_rotmat, ax_length=0.1).attach_to(base)
    tic = time.time()
    jv_list = arm.ik(tgt_pos=tgt_pos, tgt_rotmat=tgt_rotmat, option="multiple")
    toc = time.time()
    print(toc - tic)
    if jv_list is not None:
        for jnt_values in jv_list:
            arm.goto_given_conf(jnt_values=jnt_values)
            arm_mesh = arm.gen_meshmodel(alpha=.3)
            arm_mesh.attach_to(base)
    tmp_arm_stick = arm.gen_stickmodel(toggle_flange_frame=True)
    tmp_arm_stick.attach_to(base)
    base.run()
