import os
import logging
import numpy as np
from tqdm import tqdm
import math
import struct

from skimage import measure
import open3d as o3d
from scipy.spatial import KDTree
import torch_geometric.transforms as T

# torch imports
import torch
import torch.nn.functional as F

# lightconvpoint imports
from lightconvpoint.datasets.dataset import get_dataset
import lightconvpoint.utils.transforms as lcp_T
from lightconvpoint.utils.logs import logs_file
from lightconvpoint.utils.misc import dict_to_device
from lightconvpoint.spatial import knn
from lightconvpoint.spatial import knn_magiccube
from lightconvpoint.spatial import knn_magiccube_pos
from lightconvpoint.utils.functional import batch_gather

import networks
import datasets
import utils.argparseFromFile as argparse


def inverse_flatten1(p1, p2, o):
    """
    真实场景隧道展平后的逆运算
    p1:拱顶
    p2：点
    O：圆心
    """
    d = math.fabs(p2[0]-p1[0])   # 弧长

    r = math.sqrt((p1[0] - o[0]) ** 2 + (p1[1] - o[1]) ** 2 + (p1[2] - o[2]) ** 2)  # 计算圆的半径
    # theta = d / r  # 计算圆心角的角度
    theta = d / 2.954
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    # 将p1沿着O到p1的向量旋转theta角度，得到p3
    x3_1 = (p1[0] - o[0]) * cos_theta + (p1[2] - o[2]) * sin_theta + o[0]
    y3_1 = p1[1]
    z3_1 = -(p1[0] - o[0]) * sin_theta + (p1[2] - o[2]) * cos_theta + o[2]
    p3 = np.array([x3_1, y3_1, z3_1])
    # 反向旋转，得到另一个可能的点p3
    x3_2 = (p1[0] - o[0]) * cos_theta - (p1[2] - o[2]) * sin_theta + o[0]
    y3_2 = p1[1]
    z3_2 = (p1[0] - o[0]) * sin_theta + (p1[2] - o[2]) * cos_theta + o[2]
    p4 = np.array([x3_2, y3_2, z3_2])

    dist1 = np.linalg.norm(p3 - p2)
    dist2 = np.linalg.norm(p4 - p2)
    if dist1 < dist2:
        pts= p3
    else:
        pts= p4  # ndarray(8306457,3)

    depth = r + (p2[2]-p1[2])  # 距离隧道圆心的深度

    v1 = pts - o
    v2 = v1 / np.linalg.norm(v1)
    p3_1 = o + depth * v2

    return p3_1


def export_mesh_and_refine_vertices_region_growing_v2(
    network,latent,
    resolution,
    padding=0,
    mc_value=0,
    device=None,
    num_pts=10000,
    refine_iter=10, 
    simplification_target=None,
    input_points=None,              # 展开后的点云
    pos=None,                       # 原始点云
    refine_threshold=None,
    out_value=np.nan,
    step = None,
    dilation_size=2,
    whole_negative_component=False,
    return_volume=False,
    kcolor=3,
):

    intensity = latent["intensity"][:,:1,:].permute(2, 1, 0).squeeze(-1)   # (1,1,644588)

    # ********************** 计算真实场景的体素 *******************************************
    bmin_pos = pos.min()
    bmax_pos = pos.max()

    if step is None:
        step= (bmax_pos - bmin_pos) / (resolution - 1)
        resolutionX_pos = resolution
        resolutionY_pos = resolution
        resolutionZ_pos = resolution
    else:
        bmin_pos = pos.min(axis=0)
        bmax_pos = pos.max(axis=0)
        resolutionX_pos = math.ceil((bmax_pos[0] - bmin_pos[0]) / step)
        resolutionY_pos = math.ceil((bmax_pos[1] - bmin_pos[1]) / step)
        resolutionZ_pos = math.ceil((bmax_pos[2] - bmin_pos[2]) / step)

    bmin_pad_pos = bmin_pos - padding * step
    bmax_pad_pos = bmin_pos + padding * step

    pos_ids = (pos - bmin_pos)/step + padding  # (646297,3)
    pos_ids = pos_ids.astype(np.int32)  # 计算每一个点处在体素中的哪个格子中

    # create the volume
    volume_pos = np.full((resolutionX_pos + 2 * padding, resolutionY_pos + 2 * padding, resolutionZ_pos + 2 * padding), -1.0,dtype=np.float16)  # 真实体素，用于最后输出
    # mask_to_see_pos = np.full((resolutionX_pos + 2 * padding, resolutionY_pos + 2 * padding, resolutionZ_pos + 2 * padding), True,dtype=bool)
    color_volume_pos = np.full((resolutionX_pos + 2 * padding, resolutionY_pos + 2 * padding, resolutionZ_pos + 2 * padding), 0, dtype=np.float16)  # 真实体素颜色，用于最后渲染

    # 创建一个空的数组，用于保存每个体素的中心点的空间坐标
    volume_centers_pos = np.zeros((resolutionX_pos + 2 * padding, resolutionY_pos + 2 * padding, resolutionZ_pos + 2 * padding, 3))  # (124,215,111,3)
    # 循环遍历所有的体素，计算每个体素的中心点的空间坐标
    for i in range(resolutionX_pos + 2 * padding):
        for j in range(resolutionY_pos + 2 * padding):
            for k in range(resolutionZ_pos + 2 * padding):

                if isinstance(bmin_pad_pos, (list, tuple, np.ndarray)):
                    vol_center = np.array([bmin_pad_pos[0] + i * step, bmin_pad_pos[1] + j * step,bmin_pad_pos[2] + k * step])  # （3,）体素的中心
                    volume_centers_pos[i, j, k] = vol_center
                else:
                    vol_center = np.array([bmin_pad_pos + i * step, bmin_pad_pos + j * step,bmin_pad_pos + k * step])  # （3,）体素的中心
                    volume_centers_pos[i, j, k] = vol_center

    # 保存每个体素中包含点的索引
    volume_pos_idx = np.full((resolutionX_pos + 2 * padding, resolutionY_pos + 2 * padding, resolutionZ_pos + 2 * padding, 10, 2), -100, dtype=np.int32)  # 真实体素，用于最后输出
    for i in range(pos_ids.shape[0]):
        for j in range(volume_pos_idx.shape[3]):
            if volume_pos_idx[pos_ids[i][0], pos_ids[i][1], pos_ids[i][2], j, 0] != -100:
                j += 1
                continue
            volume_pos_idx[pos_ids[i][0], pos_ids[i][1], pos_ids[i][2], j, 0] = intensity[i][0]
            volume_pos_idx[pos_ids[i][0],pos_ids[i][1],pos_ids[i][2], j, 1] = i
            break

    # ********************** 计算展平后的体素 *******************************************

    bmin=input_points.min()
    bmax=input_points.max()

    if step is None:
        step = (bmax-bmin) / (resolution -1)
        resolutionX = resolution
        resolutionY = resolution
        resolutionZ = resolution
    else:
        bmin = input_points.min(axis=0)
        bmax = input_points.max(axis=0)
        resolutionX = math.ceil((bmax[0]-bmin[0])/step)
        resolutionY = math.ceil((bmax[1]-bmin[1])/step)
        resolutionZ = math.ceil((bmax[2]-bmin[2])/step)

    bmin_pad = bmin - padding * step
    bmax_pad = bmax + padding * step

    pts_ids = (input_points - bmin)/step + padding  # (646297,3)
    pts_ids = pts_ids.astype(np.int32)  # 计算每一个点处在体素中的哪个格子中

    intensity = intensity.cpu()        # (646297,3)   展开后的点云坐标和强度
    intensity_ids = torch.cat((torch.tensor(pts_ids), intensity), dim=1)   # (646297,4)  体素索引
    intensity = torch.cat((torch.tensor(input_points), intensity), dim=1)  # (646297,4)  实际坐标

    # create the volume
    volume = np.full((resolutionX+2*padding, resolutionY+2*padding, resolutionZ+2*padding), np.nan, dtype=np.float16)
    mask_to_see = np.full((resolutionX+2*padding, resolutionY+2*padding, resolutionZ+2*padding), False, dtype=bool)
    color_volume = np.full((resolutionX + 2 * padding, resolutionY + 2 * padding, resolutionZ + 2 * padding), 0, dtype=np.float16)

    # 创建一个空的数组，用于保存每个体素的中心点的空间坐标
    volume_centers = np.zeros((resolutionX + 2 * padding, resolutionY + 2 * padding, resolutionZ + 2 * padding, 3))  # (124,215,111,3)
    # 循环遍历所有的体素，计算每个体素的中心点的空间坐标
    for i in range(resolutionX + 2 * padding):
        for j in range(resolutionY + 2 * padding):
            for k in range(resolutionZ + 2 * padding):
                vol_center = np.array(
                    [bmin_pad[0] + i * step, bmin_pad[1] + j * step, bmin_pad[2] + k * step])  # （3,）体素的中心
                volume_centers[i, j, k] = vol_center


    while(pts_ids.shape[0] > 0):

        # print("Pts", pts_ids.shape)

        # creat the mask
        mask = np.full((resolutionX+2*padding, resolutionY+2*padding, resolutionZ+2*padding), False, dtype=bool)
        mask[pts_ids[:,0], pts_ids[:,1], pts_ids[:,2]] = True

        intensity_ids = intensity_ids.long()  # 将索引值转换为整数类型
        for i in range(intensity_ids.shape[0]):
            color_volume[intensity_ids[i, 0].item(), intensity_ids[i, 1].item(), intensity_ids[i, 2].item()] = intensity_ids[i, 3].item()

        # dilation
        for i in tqdm(range(pts_ids.shape[0]), ncols=100, disable=True):
            xc = int(pts_ids[i,0])
            yc = int(pts_ids[i,1])
            zc = int(pts_ids[i,2])
            mask[max(0, xc-dilation_size):xc+dilation_size, max(0, yc-dilation_size):yc+dilation_size, max(0, zc-dilation_size):zc+dilation_size] = True
            color_volume[max(0, xc-dilation_size):xc+dilation_size, max(0, yc-dilation_size):yc+dilation_size, max(0, zc-dilation_size):zc+dilation_size] = intensity[i, 3].item()  

        # get the valid points
        valid_points_coord = np.argwhere(mask).astype(np.float32)
        valid_points = valid_points_coord * step + bmin_pad

        # get the prediction for each valid points
        z = []
        colors = []
        near_surface_samples_torch = torch.tensor(valid_points, dtype=torch.float, device=device)
        for pnts in tqdm(torch.split(near_surface_samples_torch,num_pts,dim=0), ncols=100, disable=True):      # pnts（5000，3）

            latent["pos_non_manifold"] = pnts.unsqueeze(0)  # （5000，3）

            latent["kcolor"] = kcolor


            # occ_hat, color = network.from_latent(latent)     # （1，2，5000）    # ****************************计算网络*******************************
            occ_hat, color = network.from_latent(latent)

            # get class and max non class
            class_dim = 1
            occ_hat = torch.stack([occ_hat[:, class_dim] , occ_hat[:,[i for i in range(occ_hat.shape[1]) if i!=class_dim]].max(dim=1)[0]], dim=1)
            occ_hat = F.softmax(occ_hat, dim=1)
            occ_hat[:, 0] = occ_hat[:, 0] * (-1)
            if class_dim == 0:
                occ_hat = occ_hat * (-1)

            # occ_hat = -occ_hat.sum(dim=1)
            occ_hat = occ_hat.sum(dim=1)          # （1，5000）
            outputs = occ_hat.squeeze(0)          # （5000）

            # 将张量展平为一维，并转换为Python列表
            flat_list = outputs.flatten().tolist()
            # 打印列表
            print(flat_list)

            z.append(outputs.detach().cpu().numpy())
            colors.append(torch.tensor(color.detach().cpu().numpy()))
            
            
        z = np.concatenate(z,axis=0)
        z = z.astype(np.float64)   # （92846，）
        colors = torch.cat(colors, dim=2).squeeze(0).transpose(0,1)       # (92846,3)
        colors_ids = torch.zeros_like(colors)        # 计算每个颜色所在的体素索引
        for i in range(colors.shape[0]):
            colors_ids[i][0] = (colors[i][0] - bmin[0])/step + padding  # (365337,3)
            colors_ids[i][1] = (colors[i][1] - bmin[1])/step + padding  # (365337,3)
            colors_ids[i][2] = (colors[i][2] - bmin[2])/step + padding  # (365337,3)
            colors_ids[i][3] = colors[i][3]

        colors_ids = colors_ids.type(torch.int32)  # 计算每一个点处在体素中的哪个格子中     (365337,4)


        for i in range(colors_ids.shape[0]):
            color_volume[colors_ids[i, 0].item(), colors_ids[i, 1].item(), colors_ids[i, 2].item()] = colors_ids[i, 3].item()    # (297,196,25)
          
        # update the volume
        volume[mask] = z

        # create the masks
        mask_pos = np.full((resolutionX+2*padding, resolutionY+2*padding, resolutionZ+2*padding), False, dtype=bool)
        mask_neg = np.full((resolutionX+2*padding, resolutionY+2*padding, resolutionZ+2*padding), False, dtype=bool)

        
        # dilation
        for i in tqdm(range(pts_ids.shape[0]), ncols=100, disable=True):
            xc = int(pts_ids[i,0])
            yc = int(pts_ids[i,1])
            zc = int(pts_ids[i,2])
            mask_to_see[xc,yc,zc] = False
            if volume[xc,yc,zc] <= 0:
                mask_neg[max(0,xc-dilation_size):xc+dilation_size, 
                                 max(0,yc-dilation_size):yc+dilation_size,
                                 max(0,zc-dilation_size):zc+dilation_size] = True
            if volume[xc,yc,zc] >= 0:
                mask_pos[max(0,xc-dilation_size):xc+dilation_size, 
                                 max(0,yc-dilation_size):yc+dilation_size,
                                 max(0,zc-dilation_size):zc+dilation_size] = True

        # get the new points
        new_mask = (mask_neg & (volume>=0) & mask_to_see) | (mask_pos & (volume<=0) & mask_to_see)
        pts_ids = np.argwhere(new_mask).astype(np.int32)


    volume[0:padding, :, :] = -1.0
    volume[-padding:, :, :] = -1.0
    volume[:, 0:padding, :] = -1.0
    volume[:, -padding:, :] = -1.0
    volume[:, :, 0:padding] = -1.0
    volume[:, :, -padding:] = -1.0


    # volume[np.isnan(volume)] = out_value
    maxi = volume[~np.isnan(volume)].max()
    mini = volume[~np.isnan(volume)].min()

    if not (maxi > mc_value and mini < mc_value):
        return None

    if return_volume:
        return volume

    # 找到volume中值等于1的索引
    idx = np.where(volume >= 0)

    # 找到对应的volume_centers
    volume_centers_true = volume_centers[idx]     # 体素中为true 对应的中心坐标  ndarray（8249183，3）

    # # 使用 volume_centers 数组来计算每个顶点的实际空间坐标
    # for i in range(len(verts)):
    #     if (np.isnan(verts[i][0])):
    #         continue
    #     verts[i] = volume_centers[int(verts[i][0]), int(verts[i][1]), int(verts[i][2])]  # 真实场景下的的节点坐标

    volume_real_pos_center = np.zeros_like(volume_centers_true)   # 还原后volume为true的真实体素坐标

    center_x = -0.063  # 龙阳隧道圆心参数
    center_z = 1.387
    center_r = 2.954

    for i in range(volume_centers_true.shape[0]):
        # if (np.isnan(volume_centers_true[i][0])):
        #     continue
        P1 = np.array([center_x, volume_centers_true[i][1], center_z + center_r])  # 拱顶
        O = np.array([center_x, volume_centers_true[i][1], center_z])  # 拱顶
        volume_real_pos_center[i] = inverse_flatten1(P1, volume_centers_true[i], O)

    volume_real_pos_center_ids = (volume_real_pos_center - bmin_pos)/step + padding  # (646297,3)
    volume_real_pos_center_ids = volume_real_pos_center_ids.astype(np.int32)  # 计算真实场景下每一个点处在体素中的哪个格子中 ndarray(5000,3)

    # max_indices = np.argpartition(volume_real_pos_center_ids, -3, axis=0)[-3:]    # 查看体素索引的最值
    # max_values = volume_real_pos_center_ids[max_indices, np.arange(3)]
    # min_indices = np.argpartition(volume_real_pos_center_ids, 3, axis=0)[:3]
    # min_values = volume_real_pos_center_ids[min_indices, np.arange(3)]

    for i in range(volume_real_pos_center_ids.shape[0]):
        if volume_real_pos_center_ids[i][0] >= 0 and volume_real_pos_center_ids[i][0] <(volume_pos.shape[0]):
            if volume_real_pos_center_ids[i][1] >= 0 and volume_real_pos_center_ids[i][1] < (volume_pos.shape[1]):
                if volume_real_pos_center_ids[i][2] >= 0 and volume_real_pos_center_ids[i][2] <(volume_pos.shape[2]):
                    volume_pos[volume_real_pos_center_ids[i][0], volume_real_pos_center_ids[i][1], volume_real_pos_center_ids[i][2]] = 1.0

    # compute the marching cubes
    verts, faces, _, _ = measure.marching_cubes(     # verts:ndarray(70854,3)  faces:ndarray(142246,3)
        volume=volume_pos.copy(),
        level=mc_value,
    )  # 根据体素计算节点和面信息

    # # compute the marching cubes
    # verts, faces, _, _ = measure.marching_cubes(
    #         volume=volume.copy(),
    #         level=mc_value,
    #         )         # 根据体素计算节点和面信息  verts ndarray(7786036,3) nan


    # 使用 volume_centers 数组来计算每个顶点的实际空间坐标

    verts_real = np.zeros_like(verts)   # 真实场景下的的节点坐标
    for i in range(len(verts)):
        verts_real[i] = volume_centers_pos[int(verts[i][0]), int(verts[i][1]), int(verts[i][2])]

    # with open('/home/luyue/code/POCO-main/data/SceneNet50/verts_real.txt', 'a') as f:
    #     for i in range(verts_real.shape[0]):  # 遍历每个点
    #         x, y, z = verts_real[i]  # 获取点的xyz坐标
    #         f.write("{:.6f} {:.6f} {:.6f}\n".format(x, y, z))

    verts_real_ids = (verts_real - bmin_pos)/step + padding  # (646297,3)
    verts_real_ids = verts_real_ids.astype(np.int32)  # 计算每一个节点真实坐标处在体素中的哪个格子中

    colors = colors[:,:4]
    all_color_flatten = torch.cat((torch.tensor(colors), intensity), dim=0)  # (1010825,4)  所有展平后的颜色
    all_color_flatten_knn = (all_color_flatten[:, :3]).unsqueeze(0).permute(0, 2, 1)            # 将变量变成knn函数的数据输入格式
    all_color_flatten_pos = all_color_flatten[:, :3].squeeze(0).permute(0,1)
    all_color_flatten_cls = all_color_flatten[:, 3:]

    real_all_color_flatten = np.zeros_like(all_color_flatten_pos)  # 还原后volume的颜色
    for i in range(all_color_flatten_pos.shape[0]):
        # if (np.isnan(volume_centers_true[i][0])):
        #     continue
        P1 = np.array([center_x, all_color_flatten_pos[i][1], center_z + center_r])  # 拱顶
        O = np.array([center_x, all_color_flatten_pos[i][1], center_z])  # 拱顶
        real_all_color_flatten[i] = inverse_flatten1(P1, np.array(all_color_flatten_pos[i]), O)

    real_all_color_flatten_ids = (real_all_color_flatten - bmin_pos)/step + padding  # (646297,3)
    real_all_color_flatten_ids = real_all_color_flatten_ids.astype(np.int32)  # 计算每一个节点真实坐标处在体素中的哪个格子中

    all_color_flatten_inverse = torch.cat((torch.tensor(real_all_color_flatten_ids), all_color_flatten_cls), dim=1)  # 真实场景体素中的每个体素颜色

    for i in range(all_color_flatten_inverse.shape[0]):
        color_volume_pos[all_color_flatten_inverse[i, 0].int(), all_color_flatten_inverse[i, 1].int(), all_color_flatten_inverse[i, 2].int()] = all_color_flatten_inverse[i, 3].item()


    verts_colors = np.zeros((verts_real_ids.shape[0], 1), dtype=np.int32)  # （326936，1） 真实场景下，每个体素的颜色
    verts_alter = np.zeros_like(verts_real)   # 真实场景下，修改后的节点坐标
    verts_alter_list = []
    verts_colors_list = []

    # knn寻找最近邻三个点（效率慢）
    # # real_all_color_flatten = torch.tensor(real_all_color_flatten).unsqueeze(0).permute(0, 2, 1)  # 将真实场景下的颜色和坐标转换成knn函数的输入数据格式
    # for i in tqdm(range(verts_colors.shape[0]), ncols=100):
    #     # pass
    #     color_tmp = verts_real_ids[i]
    #     # verts_colors[i], pos_index = knn_magiccube(color_tmp, color_volume_pos, 10)
    #     verts_colors[i], pos_index = knn_magiccube(color_tmp, volume_pos_idx, 10)
    #
    #     pos_index = torch.tensor(pos_index)
    #     # print("pos_index1",pos_index.size())
    #     pos_index = torch.tensor(pos[pos_index]).transpose(0,1).unsqueeze(0)
    #     # print("pos_index2", pos_index.size())
    #
    #     verts_real_knn = torch.tensor(verts_real[i]).unsqueeze(0).unsqueeze(2)
    #     indices = knn(pos_index, verts_real_knn, 3).squeeze(0).squeeze(0)
    #     pos_index = pos_index.squeeze(0).transpose(0,1)
    #     pos_index = pos_index[indices]
    #     verts_alter[i] = torch.sum(pos_index,dim=0)/3

    # real_all_color_flatten = torch.tensor(real_all_color_flatten).unsqueeze(0).permute(0, 2, 1)  # 将真实场景下的颜色和坐标转换成knn函数的输入数据格式

    # for i in tqdm(range(verts_colors.shape[0]), ncols=100):
    #     # pass
    #     color_tmp = verts_real_ids[i]
    #     # verts_colors[i], pos_index = knn_magiccube(color_tmp, color_volume_pos, 10)
    #     verts_colors[i], pos_index = knn_magiccube(color_tmp, volume_pos_idx, 10)
    #
    #     pos_index = torch.tensor(pos_index)
    #     pos_index = torch.tensor(pos[pos_index])  # (11,3)
    #     verts_real_knn = torch.tensor(verts_real[i]).unsqueeze(0)      # (1,3)
    #
    #     distances = torch.norm(pos_index - verts_real_knn, dim=1)  # 计算每个点与pos_index之间的欧氏距离
    #     _, indices = torch.topk(distances, k=3, largest=False)  # 找到距离最近的三个点的索引
    #     nearest_points = pos_index[indices]  # 获取距离最近的三个点的坐标
    #     verts_alter[i] = torch.sum(nearest_points,dim=0)/3

    # for i in tqdm(range(verts_colors.shape[0]), ncols=100):
    #     # pass
    #     color_tmp = verts_real_ids[i]
    #     # verts_colors[i], pos_index = knn_magiccube(color_tmp, color_volume_pos, 10)
    #     verts_colors[i] = knn_magiccube_pos(color_tmp, color_volume_pos, 10)

    # **************knn邻居点插值和节点修改*******************************
    intensity = intensity[:,3:]
    pos = torch.tensor(pos).transpose(0, 1).unsqueeze(0)
    intensity = torch.tensor(intensity).transpose(0, 1).unsqueeze(0)

    for points in tqdm(torch.split(torch.tensor(verts_real), 300000, dim=0), ncols=100, disable=True):

        points = points.transpose(0,1).unsqueeze(0)

        indices = knn(pos, points, kcolor)
        pts_indice=indices[:,:,:3]
        points_indice = batch_gather(pos, 2, pts_indice).squeeze(0).permute(1,2,0)
        intensity_indice = batch_gather(intensity, 2, indices).squeeze(0).permute(1, 2, 0)

        points_sum = torch.sum(points_indice, dim=1)/3
        col = torch.sum(intensity_indice, dim=1)/kcolor
        verts_alter_list.append(points_sum)
        verts_colors_list.append(col)

    verts_alter = torch.cat(verts_alter_list, dim=0).squeeze(0)
    verts_colors = torch.cat(verts_colors_list, dim=0).squeeze(0)
    # **************knn邻居点插值和节点修改*******************************


    faces_colors = np.zeros((faces.shape[0], 1), dtype=np.int32)
    for i in range(faces.shape[0]):
        v1, v2, v3 = faces[i]
        c1, c2, c3 = verts_colors[v1], verts_colors[v2], verts_colors[v3]
        face_color = int((c1 + c2 + c3) / 3)
        faces_colors[i] = face_color
        # faces_colors[i] = 226

    # 输出到PLY文件
    with open('all_seg_000000_color.ply', 'wb') as f:
        # 写入文件头
        f.write(b'ply\n')
        f.write(b'format binary_little_endian 1.0\n')
        f.write(b'element vertex %d\n' % len(verts))
        f.write(b'property float x\n')
        f.write(b'property float y\n')
        f.write(b'property float z\n')
        f.write(b'property uchar red\n')
        f.write(b'property uchar green\n')
        f.write(b'property uchar blue\n')
        f.write(b'property uchar alpha\n')
        f.write(b'element face %d\n' % len(faces))
        f.write(b'property list uchar int vertex_indices\n')
        f.write(b'property uchar red\n')
        f.write(b'property uchar green\n')
        f.write(b'property uchar blue\n')
        f.write(b'property uchar alpha\n')
        f.write(b'end_header\n')

        # 写入顶点数据
        for i, vert in enumerate(verts_alter):
        # for i, vert in enumerate(verts_real):
            x, y, z = vert
            # r, g, b = face_colors[i]
            r = int(verts_colors[i])
            g = int(verts_colors[i])
            b = int(verts_colors[i])
            a = int(verts_colors[i])

            f.write(struct.pack('<fffBBBB', x, y, z, r, g, b, a))

        # 写入面数据
        # for face, color in zip(faces, face_colors):
        for face, color in zip(faces, faces_colors):
            f.write(struct.pack('<B', 3))
            f.write(struct.pack('<iii', face[0], face[1], face[2]))
            f.write(struct.pack('<BBBB', int(color), int(color), int(color), 255))

        return None

        # # 输出到PLY文件
        # with open('all_seg_000000_color_alter.ply', 'wb') as f:
        #     # 写入文件头
        #     f.write(b'ply\n')
        #     f.write(b'format binary_little_endian 1.0\n')
        #     f.write(b'element vertex %d\n' % len(verts))
        #     f.write(b'property float x\n')
        #     f.write(b'property float y\n')
        #     f.write(b'property float z\n')
        #     f.write(b'property uchar red\n')
        #     f.write(b'property uchar green\n')
        #     f.write(b'property uchar blue\n')
        #     f.write(b'property uchar alpha\n')
        #     f.write(b'element face %d\n' % len(faces))
        #     f.write(b'property list uchar int vertex_indices\n')
        #     f.write(b'property uchar red\n')
        #     f.write(b'property uchar green\n')
        #     f.write(b'property uchar blue\n')
        #     f.write(b'property uchar alpha\n')
        #     f.write(b'end_header\n')
        #
        #     # 写入顶点数据
        #     for i, vert in enumerate(verts_alter):
        #     # for i, vert in enumerate(verts_real):
        #         x, y, z = vert
        #         # r, g, b = face_colors[i]
        #         r = int(verts_colors[i])
        #         g = int(verts_colors[i])
        #         b = int(verts_colors[i])
        #         a = int(verts_colors[i])
        #
        #         f.write(struct.pack('<fffBBBB', x, y, z, r, g, b, a))
        #
        #     # 写入面数据
        #     # for face, color in zip(faces, face_colors):
        #     for face, color in zip(faces, faces_colors):
        #         f.write(struct.pack('<B', 3))
        #         f.write(struct.pack('<iii', face[0], face[1], face[2]))
        #         f.write(struct.pack('<BBBB', int(color), int(color), int(color), 255))


    # removing the nan values in the vertices
    # values = verts.sum(axis=1)
    # o3d_verts = o3d.utility.Vector3dVector(verts)
    # values = verts_alter.sum(axis=1)
    values = verts_real.sum(axis=1)
    o3d_verts = o3d.utility.Vector3dVector(verts_real)
    # o3d_verts = o3d.utility.Vector3dVector(verts_alter)
    o3d_faces = o3d.utility.Vector3iVector(faces)
    mesh = o3d.geometry.TriangleMesh(o3d_verts, o3d_faces)
    mesh.remove_vertices_by_mask(np.isnan(values))
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)



    # if refine_iter > 0:
    #
    #     dirs = verts - np.floor(verts)
    #     dirs = (dirs>0).astype(dirs.dtype)
    #
    #     mask = np.logical_and(dirs.sum(axis=1)>0, dirs.sum(axis=1)<2)
    #     v = verts[mask]
    #     dirs = dirs[mask]
    #
    #     # initialize the two values (the two vertices for mc grid)
    #     v1 = np.floor(v)
    #     v2 = v1 + dirs
    #
    #     # get the predicted values for both set of points
    #     v1 = v1.astype(int)
    #     v2 = v2.astype(int)
    #     preds1 = volume[v1[:,0], v1[:,1], v1[:,2]]
    #     preds2 = volume[v2[:,0], v2[:,1], v2[:,2]]
    #
    #     # get the coordinates in the real coordinate system
    #     v1 = v1.astype(np.float32)*step + bmin_pad
    #     v2 = v2.astype(np.float32)*step + bmin_pad
    #
    #     # tmp mask
    #     mask_tmp = np.logical_and(
    #                     np.logical_not(np.isnan(preds1)),
    #                     np.logical_not(np.isnan(preds2))
    #                     )
    #     v = v[mask_tmp]
    #     dirs = dirs[mask_tmp]
    #     v1 = v1[mask_tmp]
    #     v2 = v2[mask_tmp]
    #     mask[mask] = mask_tmp
    #
    #     # initialize the vertices
    #     verts = verts * step + bmin_pad
    #     v = v * step + bmin_pad
    #
    #     # iterate for the refinement step
    #     for iter_id in tqdm(range(refine_iter), ncols=50, disable=True):
    #
    #         # print(f"iter {iter_id}")
    #
    #         preds = []
    #         pnts_all = torch.tensor(v, dtype=torch.float, device=device)
    #         for pnts in tqdm(torch.split(pnts_all,num_pts,dim=0), ncols=100, disable=True):
    #
    #
    #             latent["pos_non_manifold"] = pnts.unsqueeze(0)
    #             occ_hat = network.from_latent(latent)
    #
    #             # get class and max non class
    #             class_dim = 1
    #             occ_hat = torch.stack([occ_hat[:, class_dim] , occ_hat[:,[i for i in range(occ_hat.shape[1]) if i!=class_dim]].max(dim=1)[0]], dim=1)
    #             occ_hat = F.softmax(occ_hat, dim=1)
    #             occ_hat[:, 0] = occ_hat[:, 0] * (-1)
    #             if class_dim == 0:
    #                 occ_hat = occ_hat * (-1)
    #
    #
    #             # occ_hat = -occ_hat.sum(dim=1)
    #             occ_hat = occ_hat.sum(dim=1)
    #             outputs = occ_hat.squeeze(0)
    #
    #
    #             # outputs = network.predict_from_latent(latent, pnts.unsqueeze(0), with_sigmoid=True)
    #             # outputs = outputs.squeeze(0)
    #             preds.append(outputs.detach().cpu().numpy())
    #
    #         preds = np.concatenate(preds,axis=0)
    #
    #         mask1 = (preds*preds1)>0
    #         v1[mask1] = v[mask1]
    #         preds1[mask1] = preds[mask1]
    #
    #         mask2 = (preds*preds2)>0
    #         v2[mask2] = v[mask2]
    #         preds2[mask2] = preds[mask2]
    #
    #         v = (v2 + v1)/2
    #
    #         verts[mask] = v
    #
    #         # keep only the points that needs to be refined
    #         if refine_threshold is not None:
    #             mask_vertices = (np.linalg.norm(v2 - v1, axis=1) > refine_threshold)
    #             # print("V", mask_vertices.sum() , "/", v.shape[0])
    #             v = v[mask_vertices]
    #             preds1 = preds1[mask_vertices]
    #             preds2 = preds2[mask_vertices]
    #             v1 = v1[mask_vertices]
    #             v2 = v2[mask_vertices]
    #             mask[mask] = mask_vertices
    #
    #             if v.shape[0] == 0:
    #                 break
    #             # print("V", v.shape[0])
    # else:
    #     verts = verts * step + bmin_pad

    o3d_verts = o3d.utility.Vector3dVector(verts)  # 14575625，3
    o3d_faces = o3d.utility.Vector3iVector(faces)  # 29064110，3
    mesh = o3d.geometry.TriangleMesh(o3d_verts, o3d_faces)

    if simplification_target is not None and simplification_target > 0:
        mesh = o3d.geometry.TriangleMesh.simplify_quadric_decimation(mesh, simplification_target)

    return mesh

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def main(config):    
    
    config = eval(str(config))  
    logging.getLogger().setLevel(config["logging"])
    disable_log = (config["log_mode"] != "interactive")
    device = torch.device(config["device"])
    if config["device"] == "cuda":
        torch.backends.cudnn.benchmark = True

    savedir_root = config["save_dir"]

    # create the network
    N_LABELS = config["network_n_labels"]
    latent_size = config["network_latent_size"]
    backbone = config["network_backbone"]
    decoder = {'name':config["network_decoder"], 'k': config['network_decoder_k']}
    

    logging.info("Creating the network")
    def network_function():
        return networks.Network(3, latent_size, N_LABELS, backbone, decoder)
    net = network_function()
    checkpoint = torch.load(os.path.join(savedir_root, "checkpoint.pth"))
    net.load_state_dict(checkpoint["state_dict"])
    net.to(device)
    net.eval()
    logging.info(f"Network -- Number of parameters {count_parameters(net)}")

    
    logging.info("Getting the dataset")
    DatasetClass = get_dataset(eval("datasets."+config["dataset_name"]))
    test_transform = []

    # downsample 
    if config["manifold_points"] is not None and config["manifold_points"] > 0:
        test_transform.append(lcp_T.FixedPoints(config["manifold_points"], item_list=["x", "pos", "normal", "y", "y_object"]))
    test_transform.append(lcp_T.FixedPoints(1, item_list=["pos_non_manifold", "occupancies", "y_v", "y_v_object"]))

    # add noise to data
    if (config["random_noise"] is not None) and (config["random_noise"] > 0):
        logging.info("Adding random noise")
        test_transform.append(lcp_T.RandomNoiseNormal(sigma=config["random_noise"]))

    if config["normals"]:
        logging.info("Normals as features")
        test_transform.append(lcp_T.FieldAsFeatures(["normal"]))

    # operate the permutations
    test_transform = test_transform + [
                                            lcp_T.Permutation("pos", [1,0]),
                                            lcp_T.Permutation("intensity", [1, 0]),
                                            lcp_T.Permutation("label", [1, 0]),
                                            lcp_T.Permutation("pos_center", [1, 0]),
                                            lcp_T.Permutation("angle", [1, 0]),
                                            lcp_T.Permutation("distance", [1, 0]),
                                            lcp_T.Permutation("pos_non_manifold", [1, 0]),
                                            lcp_T.Permutation("normal", [1, 0]),
                                            lcp_T.Permutation("x", [1, 0]),
                                            lcp_T.ToDict(),]
    test_transform = T.Compose(test_transform)

    # build the dataset
    gen_dataset = DatasetClass(config["dataset_root"],
                split=config["test_split"], 
                transform=test_transform, 
                network_function=network_function, 
                filter_name=config["filter_name"], 
                num_non_manifold_points=config["non_manifold_points"],
                dataset_size=config["num_mesh"]
                )

    # build the data loaders
    gen_loader = torch.utils.data.DataLoader(
        gen_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    
    with torch.no_grad():

        gen_dir = f"gen_{config['dataset_name']}"
        gen_dir += f"_{config['test_split']}"
        if config['manifold_points'] <= 0:
            gen_dir += f"_allPts"
        else:
            gen_dir += f"_{config['manifold_points']}"

        if "gen_descriptor" in config:
            gen_dir += f"_{config['gen_descriptor']}"

        savedir_mesh_root = os.path.join(savedir_root, gen_dir)


        for data in tqdm(gen_loader, ncols=100):

            shape_id = data["shape_id"].item()
            category_name = gen_dataset.get_category(shape_id)
            object_name = gen_dataset.get_object_name(shape_id)

            print(f"{shape_id} | {category_name} - {object_name} - {data['pos'].shape}")

            # create the directories
            savedir_points = os.path.join(savedir_mesh_root, "input", category_name)
            os.makedirs(savedir_points, exist_ok=True)
            savedir_mesh = os.path.join(savedir_mesh_root, "meshes", category_name)
            os.makedirs(savedir_mesh, exist_ok=True)

            # if resume skip if the file already exists
            if config["resume"]:
                if os.path.splitext(object_name)[1] == ".ply":
                    if os.path.isfile(os.path.join(savedir_mesh, object_name)):
                        continue
                else:
                    if os.path.isfile(os.path.join(savedir_mesh, object_name+".ply")):
                        continue

            data = dict_to_device(data, device)

            # save the input
            pts = data["pos"][0].transpose(1,0).cpu().numpy()
            nls = data["normal"][0].transpose(1,0).cpu().numpy()
            pts = np.concatenate([pts, nls], axis=1)
            pts = pts.astype(np.float16)
            np.savetxt(os.path.join(savedir_points, object_name+".xyz"), pts)

            # auto scale (for big scenes)
            if "gen_autoscale" in config and config["gen_autoscale"]:
                logging.info("Autoscale computation")
                autoscale_target = config["gen_autoscale_target"] # 0.01 # estimated on shapenet 3000
                pos = data["pos"][0].cpu().transpose(0,1).numpy()
                tree = KDTree(pos)
                mean_dist = tree.query(pos, 2)[0].max(axis=1).mean()
                scale = autoscale_target / mean_dist
                logging.info(f"Autoscale {scale}")
            else:
                scale = 1

            # scale the points
            data["pos"] = data["pos"] * scale


            # if too musch points and no subsample iteratively compute the latent vectors
            if data["pos"].shape[2] > 100000 and ("gen_subsample_manifold" not in config or config["gen_subsample_manifold"] is None):
                
                # create the KDTree
                pos = data["pos"][0].cpu().transpose(0,1).numpy()
                tree = KDTree(pos)

                # create the latent storage
                latent = torch.zeros((pos.shape[0], config["network_latent_size"]), dtype=torch.float)   # （645438，32）
                counts = torch.zeros((pos.shape[0],), dtype=torch.float)    # 点的总数量
                
                n_views = 3
                logging.info(f"Latent computation - {n_views} views")
                for current_value in range(0,n_views):
                    while counts.min() < current_value+1:
                        valid_ids = np.argwhere(counts.cpu().numpy()==current_value)
                        # print(valid_ids.shape)
                        pt_id = torch.randint(0, valid_ids.shape[0], (1,)).item()
                        pt = pos[valid_ids[pt_id]]
                        # k = 100000
                        k = 100000
                        distances, neighbors = tree.query(pt, k=k)

                        neighbors = neighbors[0]

                        data_partial = {
                            "pos": data["pos"][0].transpose(1,0)[neighbors].transpose(1,0).unsqueeze(0),
                            "x": data["x"][0].transpose(1,0)[neighbors].transpose(1,0).unsqueeze(0),
                            "normal": data["normal"][0].transpose(1, 0)[neighbors].transpose(1, 0).unsqueeze(0),
                            "intensity": data["intensity"][0].transpose(1, 0)[neighbors].transpose(1, 0).unsqueeze(0),
                        }

                        partial_latent = net.get_latent(data_partial, with_correction=False)["latents"]  #

                        latent[neighbors] += partial_latent[0].cpu().numpy().transpose(1,0)  # network.py-get——latent
                        counts[neighbors] += 1

                latent = latent / counts.unsqueeze(1)
                latent = latent.transpose(1,0).unsqueeze(0).to(device)
                data["latents"] = latent
                latent = data
                logging.info("Latent done")

            elif "gen_subsample_manifold" in config and config["gen_subsample_manifold"] is not None:
                    logging.info("Submanifold sampling")

                    # create the KDTree
                    pos = data["pos"][0].cpu().transpose(0,1).numpy()

                    # create the latent storage
                    latent = torch.zeros((pos.shape[0], config["network_latent_size"]), dtype=torch.float)
                    counts = torch.zeros((pos.shape[0],), dtype=torch.float)


                    iteration = 0
                    for current_value in range(config["gen_subsample_manifold_iter"]):
                        while counts.min() < current_value+1:
                            # print("iter", iteration, current_value)
                            valid_ids = torch.tensor(np.argwhere(counts.cpu().numpy()==current_value)[:,0]).long()
                            
                            if pos.shape[0] >= config["gen_subsample_manifold"]:

                                ids = torch.randperm(valid_ids.shape[0])[:config["gen_subsample_manifold"]]
                                ids = valid_ids[ids]
                                
                                if ids.shape[0] < config["gen_subsample_manifold"]:
                                    ids = torch.cat([ids, torch.randperm(pos.shape[0])[:config["gen_subsample_manifold"] - ids.shape[0]]], dim=0)
                                assert(ids.shape[0] == config["gen_subsample_manifold"])
                            else:
                                ids = torch.arange(pos.shape[0])


                            data_partial = {
                                "pos": data["pos"][0].transpose(1,0)[ids].transpose(1,0).unsqueeze(0),
                                "x": data["x"][0].transpose(1,0)[ids].transpose(1,0).unsqueeze(0)
                            }

                            partial_latent = net.get_latent(data_partial, with_correction=False)["latents"]
                            latent[ids] += partial_latent[0].cpu().numpy().transpose(1,0)
                            counts[ids] += 1

                            iteration += 1

                    latent = latent / counts.unsqueeze(1)
                    latent = latent.transpose(1,0).unsqueeze(0).to(device)
                    data["latents"] = latent
                    latent = data
                
            else:
                # all prediction
                latent = net.get_latent(data, with_correction=False)

            
            if "gen_resolution_metric" in config and config["gen_resolution_metric"] is not None:
                step = config['gen_resolution_metric'] * scale
                resolution = None
            elif config["gen_resolution_global"] is not None:
                step = None
                resolution = config["gen_resolution_global"]
            else:
                raise ValueError("You must specify either a global resolution or a metric resolution")



            print("POS", data["pos"].shape)
            mesh = export_mesh_and_refine_vertices_region_growing_v2(
                net, latent,        # latent就是得到latent之后的data
                resolution=resolution,
                padding=1,
                mc_value=0,
                device=device,
                input_points=data["pos_flatten"][0].cpu().numpy(),
                pos=data["pos"][0].cpu().numpy().transpose(1,0),
                refine_iter=config["gen_refine_iter"],
                out_value=1,
                step=step,
                kcolor=config["kcolor"],
            )

            
            if mesh is not None:

                vertices = np.asarray(mesh.vertices)
                vertices = vertices / scale
                vertices = o3d.utility.Vector3dVector(vertices)
                mesh.vertices = vertices

                print(os.path.join(savedir_mesh, object_name))

                if os.path.splitext(object_name)[1] == ".ply":
                    o3d.io.write_triangle_mesh(os.path.join(savedir_mesh, object_name), mesh)
                else:
                    o3d.io.write_triangle_mesh(os.path.join(savedir_mesh, object_name+".ply"), mesh)

            else:
                logging.warning("mesh is None")


def replace_values_of_config(config, config_update):

    for key, value in config_update.items():
        if key not in config:
            print(f"replace warning unknown key '{key}'")
            continue
        if isinstance(value, dict):
            config[key] = replace_values_of_config(config[key], value)
        else:
            config[key] = value
    return config

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("trimesh").setLevel(logging.CRITICAL)

    parser = argparse.ArgumentParserFromFile(description='Process some integers.')
    parser.add_argument('--config_default', type=str, default="configs/config_default.yaml")
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--num_mesh', type=int, default=None)
    parser.add_argument("--gen_refine_iter", type=int, default=10)

    parser.update_file_arg_names(["config_default", "config"])
    config = parser.parse(use_unknown=True)
    
    logging.getLogger().setLevel(config["logging"])
    if config["logging"] == "DEBUG":
        config["threads"] = 0
    
    config["save_dir"] = os.path.dirname(config["config"])

    main(config)
