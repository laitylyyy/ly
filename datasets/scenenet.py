import os
import logging
import torch
from torch_geometric.data import Dataset, Data
import importlib
from pathlib import Path
import numpy as np
import math
import trimesh
from scipy.optimize import leastsq

class SceneNet(Dataset):

    
    def __init__(self,
                 root,
                 train=True,
                 transform=None, split="training", filter_name=None, dataset_size=None, 
                 point_density=None,
                 **kwargs):


        super().__init__(root, transform, None)

        logging.info("Dataset - SceneNet")

        self.split = split
        self.point_density = point_density

        # self.filenames = [
        # "1Bathroom/107_labels.obj.ply",
        # "1Bathroom/1_labels.obj.ply",
        # "1Bathroom/28_labels.obj.ply",
        # "1Bathroom/29_labels.obj.ply",
        # "1Bathroom/4_labels.obj.ply",
        # "1Bathroom/5_labels.obj.ply",
        # "1Bathroom/69_labels.obj.ply",
        # "1Bedroom/3_labels.obj.ply",
        # "1Bedroom/77_labels.obj.ply",
        # "1Bedroom/bedroom27.obj.ply",
        # "1Bedroom/bedroom_1.obj.ply",
        # "1Bedroom/bedroom_68.obj.ply",
        # "1Bedroom/bedroom_wenfagx.obj.ply",
        # "1Bedroom/bedroom_xpg.obj.ply",
        # "1Kitchen/1-14_labels.obj.ply",
        # "1Kitchen/102.obj.ply",
        # "1Kitchen/13_labels.obj.ply",
        # "1Kitchen/2.obj.ply",
        # "1Kitchen/35_labels.obj.ply",
        # "1Kitchen/kitchen_106_blender_name_and_mat.obj.ply",
        # "1Kitchen/kitchen_16_blender_name_and_mat.obj.ply",
        # "1Kitchen/kitchen_76_blender_name_and_mat.obj.ply",
        # "1Living-room/cnh_blender_name_and_mat.obj.ply",
        # "1Living-room/living_room_33.obj.ply",
        # "1Living-room/lr_kt7_blender_scene.obj.ply",
        # "1Living-room/pg_blender_name_and_mat.obj.ply",
        # "1Living-room/room_89_blender.obj.ply",
        # "1Living-room/room_89_blender_no_paintings.obj.ply",
        # "1Living-room/yoa_blender_name_mat.obj.ply",
        # "1Office/2_crazy3dfree_labels.obj.ply",
        # "1Office/2_hereisfree_labels.obj.ply",
        # "1Office/4_3dmodel777.obj.ply",
        # "1Office/4_hereisfree_labels.obj.ply",
        # "1Office/7_crazy3dfree_old_labels.obj.ply",
        # ]
        self.filenames = [
            "beijing_zf_circle/all_seg_000000.ply",
        ]

        # self.filenames = [
        #     # "beijing_zf/all_seg_000000",
        #     # "beijing_zf/all_seg_000001",
        #     # "changzhou_leica/all_seg_000000",
        #     # "changzhou_leica/all_seg_000001",
        #     # "changzhou_leica/all_seg_000002",
        #     # "chengdu_faro/all_seg_000000",
        #     # "chengdu_faro/all_seg_000001",
        #     # "chongqing_faro/all_seg_000000",
        #     # "chongqing_faro/all_seg_000001",
        #     # "chongqing_faro/all_seg_000002",
        #     "chongqing_zf/all_seg_000000",
        #     "chongqing_zf/all_seg_000001",
        #     "longyan_faro/all_seg_000000",
        #     "longyan_faro/all_seg_000001",
        #     "longyan_faro/all_seg_000002",
        #     "qingdao_leica/all_seg_000000",
        #     "qingdao_leica/all_seg_000001",
        #     "shanxi_zf/all_seg_000000",
        #     "shanxi_zf/all_seg_000001",
        #     "shanxi_zf/all_seg_000002",
        #     "shenzhen_faro/all_seg_000000",
        #     "shenzhen_faro/all_seg_000001",
        #     "tianjin_leica/all_seg_000000",
        #     "tianjin_leica/all_seg_000001",
        #     "tianjin_leica/all_seg_000002",
        # ]

        self.filenames = [os.path.join(self.root, filename) for filename in self.filenames]
        self.filenames.sort()

        self.dataset_size = dataset_size
        if self.dataset_size is not None:
            self.filenames = self.filenames[:self.dataset_size]

        logging.info(f"Dataset - len {len(self.filenames)}")

    def _download(self): # override _download to remove makedirs
        pass

    def download(self):
        pass

    def _process(self):
        pass

    def len(self):
        return len(self.filenames)

    def get_category(self, idx):
        return self.filenames[idx].split("/")[-2]

    def get_object_name(self, idx):
        return self.filenames[idx].split("/")[-1]

    def get_class_name(self, idx):
        return "n/a"

    def get_data_for_evaluation(self, idx):
        raise NotImplementedError
        scene = self.filenames[idx]
        input_pointcloud = np.load(scene)
        return input_pointcloud, None


    def flatten(self, pos, scene):     # pos（646297，3）
        pos_flatten = torch.zeros((pos.shape[0],pos.shape[1]), dtype=torch.float)
        if (scene=='BIM'):
            pass
        else:
            center_x = 0.163  # 龙阳隧道圆心参数 -0.063
            center_z = 1.087  # 1.387
            r = 2.754         # 2.954

            for i in range(pos.shape[0]):
                P1 = torch.tensor([center_x, pos[i, 1], center_z + r])  # 拱顶
                P2 = pos[i]
                O = torch.tensor([center_x, pos[i, 1], center_z])  # 圆心
                OP1 = P1 - O
                OP2 = P2 - O
                cos_theta = torch.dot(OP1, OP2) / (torch.norm(OP1) * torch.norm(OP2))
                theta = math.acos(cos_theta.item())
                length = r * theta  # 此处圆弧半径设置为2
                dist = torch.norm(P2 - O).item()
                if (pos[i][0] > center_x):
                    pos_flatten[i][0] = center_x + length
                    pos_flatten[i][1] = pos[i][1]
                    pos_flatten[i][2] = center_z + dist
                else:
                    pos_flatten[i][0] = center_x - length
                    pos_flatten[i][1] = pos[i][1]
                    pos_flatten[i][2] = center_z + dist

            # with open('/home/luyue/code/POCO-main_ours_tunnel/data/SceneNet100/beijing_zf_circle/flatten.txt', 'a') as f:
            #     # f.write(' '.join(map(str, centers1)) + '\n')
            #     for i in range(pos_flatten.shape[0]):  # 遍历每个点
            #         x, y, z = pos_flatten[i]  # 获取点的xyz坐标
            #         itensity = its[i][0]
            #         f.write("{:.6f} {:.6f} {:.6f} {:.6f}\n".format(x, y, z, itensity))
        return pos_flatten


    def get(self, idx):
        """Get item."""

        # load the mesh
        scene_filename = self.filenames[idx]

        path_parts = os.path.split(scene_filename)
        scene = path_parts[-2].split('/')[-1]    # 用来获取当前是BIM还是真实场景

        data = np.loadtxt(scene_filename+".txt", dtype=np.float32)

        pos = data[:, :3]
        its = data[:, 3:4]
        lbl = data[:, 4:5]
        pos_center = data[:, 5:9] # 包含坐标xyz和半径r
        angle = data[:, 9:10]
        dist = data[:, 10:11]
        nls = data[:, 11:]


        pos = torch.tensor(pos, dtype=torch.float)    # （646297，3）
        pos_sdb = torch.tensor(pos, dtype=torch.float)  # （646297，3）
        its = torch.tensor(its, dtype=torch.float)    # （646297，1）
        lbl = torch.tensor(lbl, dtype=torch.float)    # （646297，1）
        pos_center = torch.tensor(pos_center, dtype=torch.float)  # （646297，4）
        angle = torch.tensor(angle, dtype=torch.float)    # （646297，1）
        dist = torch.tensor(dist, dtype=torch.float)      # （646297，1）
        # nls = torch.tensor(nls, dtype=torch.float)
        its = its.repeat(1, 3)

        pos_non_manifold = torch.zeros((1,3), dtype=torch.float)   # (1,3)
        pos_non_manifold_addinfo = torch.zeros((1,3), dtype=torch.float) # intensity+angle+distance

        pos_flatten = self.flatten(pos, scene)   # pos tensor(814380,3)
        # pos_flatten = self.flatten(pos, its, scene)  # pos tensor(814380,3)

        # data = Data(shape_id=idx, x=torch.ones_like(pos),
        #             normal=nls, intensity=its, label=lbl, pos_center=pos_center, angle=angle, distance=dist,
        #             pos=pos, pos_sdb=pos_sdb, pos_non_manifold=pos_non_manifold, pos_non_manifold_addinfo=pos_non_manifold_addinfo
        #             )

        data = Data(shape_id=idx, x=torch.ones_like(pos),
                    normal=its, intensity=its, pos_flatten=pos_flatten,
                    pos=pos, pos_non_manifold=pos_non_manifold,
                    )

        return data