import os
import numpy as np
import sys
sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm
import wrs.modeling.geometric_model as mgm
import wrs.modeling.collision_model as mcm
import wrs.modeling.model_collection as mmc
import wrs.robot_sim._kinematics.jlchain as rkjlc
import wrs.robot_sim.end_effectors.single_contact.single_contact_interface as si


class SuctionCupBig(si.SCTInterface):

    def __init__(self, pos=np.zeros(3), rotmat=np.eye(3), cdmesh_type='box', name='suction_cup', enable_cc=True):
        super().__init__(pos=pos, rotmat=rotmat, cdmesh_type=cdmesh_type, name=name)
        this_dir, this_filename = os.path.split(__file__)
        cpl_end_pos = self.coupling.gl_flange_pose_list[0][0]
        cpl_end_rotmat = self.coupling.gl_flange_pose_list[0][1]
        self.jlc = rkjlc.JLChain(pos=cpl_end_pos, rotmat=cpl_end_rotmat, n_dof=0, name='suction_cup_jlc')
        # 设置anchor的link属性
        self.jlc.anchor.lnk_list[0].name = "suction_cup"
        self.jlc.anchor.lnk_list[0].cmodel = mcm.CollisionModel(os.path.join(this_dir, "meshes", "suction_cup_2.stl"),
                                                                 name="suction_cup")
        self.jlc.anchor.lnk_list[0].cmodel.rgba = np.array([.55, .55, .55, 1])

        # 设置tcp位置
        self.jlc.finalize(tcp_loc_pos=np.array([0, 0, .0467]), tcp_loc_rotmat=np.eye(3))

        # suction center (acting center)
        self.suction_center_pos = np.array([0, 0, .0467])
        self.loc_acting_center_pos = self.suction_center_pos
        self.loc_acting_center_rotmat = np.eye(3)
        # collision detection
        if enable_cc:
            self.cdelements = [self.jlc.anchor.lnk_list[0]]

    def fix_to(self, pos, rotmat):
        self._pos = pos
        self._rotmat = rotmat
        self.coupling.fix_to(self._pos, self._rotmat)
        cpl_end_pos = self.coupling.gl_flange_pose_list[0][0]
        cpl_end_rotmat = self.coupling.gl_flange_pose_list[0][1]
        self.jlc.fix_to(cpl_end_pos, cpl_end_rotmat)

    def gen_meshmodel(self, rgb=None, alpha=None, toggle_tcp_frame=False, toggle_jnt_frames=False,
                      toggle_cdprim=False, toggle_cdmesh=False):
        mm_collection = mmc.ModelCollection(name=self.name+'_meshmodel')
        self.coupling.gen_meshmodel(rgb=rgb,
                                    alpha=alpha,
                                    toggle_flange_frame=False,
                                    toggle_root_frame=False,
                                    toggle_cdmesh=toggle_cdmesh,
                                    toggle_cdprim=toggle_cdprim).attach_to(mm_collection)
        self.jlc.gen_meshmodel(rgb=rgb,
                               alpha=alpha,
                               toggle_flange_frame=False,
                               toggle_jnt_frames=toggle_jnt_frames,
                               toggle_cdmesh=toggle_cdmesh,
                               toggle_cdprim=toggle_cdprim).attach_to(mm_collection)
        if toggle_tcp_frame:
            suction_center_gl_pos = self._rotmat.dot(self.suction_center_pos) + self._pos
            suction_center_gl_rotmat = self._rotmat.dot(self.loc_acting_center_rotmat)
            mgm.gen_myc_frame(pos=suction_center_gl_pos, rotmat=suction_center_gl_rotmat).attach_to(mm_collection)
        return mm_collection


if __name__ == '__main__':
    import wrs.visualization.panda.world as wd

    base = wd.World(cam_pos=[.5, .5, .5], lookat_pos=[0, 0, 0])
    # mgm.gen_frame().attach_to(base)
    grpr = SuctionCupBig(enable_cc=True)
    grpr.gen_meshmodel(toggle_tcp_frame=False, rgb=rm.const.gray, alpha=1).attach_to(base)
    # grpr.gen_stickmodel(toggle_jnt_frames=False).attach_to(base)
    # grpr.fix_to(pos=np.array([0, .3, .2]), rotmat=rm.rotmat_from_axangle([1, 0, 0], .05))
    base.run()
