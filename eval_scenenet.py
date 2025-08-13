import argparse
import logging
import os
import pandas as pd
import trimesh
import numpy as np
from datasets import SceneNet
import trimesh
from sklearn.neighbors import KDTree
import open3d as o3d
import torch
from tqdm import tqdm
from lightconvpoint.spatial import knn
from lightconvpoint.utils.functional import batch_gather

from multiprocessing import Pool
from functools import partial

def distance_p2p(points_src, normals_src, points_tgt, normals_tgt):
    ''' Computes minimal distances of each point in points_src to points_tgt.
    Args:
        points_src (numpy array): source points
        normals_src (numpy array): source normals
        points_tgt (numpy array): target points
        normals_tgt (numpy array): target normals
    '''

    logging.debug(f"distance_p2p - {points_tgt.shape} {points_src.shape}")

    logging.debug("distance_p2p - KDTree construction")
    kdtree = KDTree(points_tgt)

    logging.debug("distance_p2p - query")
    dist, idx = kdtree.query(points_src)
    idx = idx[:,0]

    logging.debug("distance_p2p - normals")
    if normals_src is not None and normals_tgt is not None:
        normals_src = \
            normals_src / np.linalg.norm(normals_src, axis=-1, keepdims=True)
        normals_tgt = \
            normals_tgt / np.linalg.norm(normals_tgt, axis=-1, keepdims=True)

        normals_dot_product = (normals_tgt[idx] * normals_src).sum(axis=-1)
        # Handle normals that point into wrong direction gracefully
        # (mostly due to mehtod not caring about this in generation)
        normals_dot_product = np.abs(normals_dot_product)
    else:
        normals_dot_product = np.array(
            [np.nan] * points_src.shape[0], dtype=np.float32)
    return dist, normals_dot_product

def get_threshold_percentage(dist, thresholds):
    ''' Evaluates a point cloud.
    Args:
        dist (numpy array): calculated distance
        thresholds (numpy array): threshold values for the F-score calculation
    '''
    in_threshold = [
        (dist <= t).mean() for t in thresholds
    ]
    return in_threshold


def process_meshes(source_filename, F_threshold):

    source_filename, shape_id = source_filename   # 'data/SceneNet/1Kitchen/2.obj.ply'

    pred_filename = source_filename.split(args.gtdir)[-1]
    if pred_filename[0] == "/":
        pred_filename = pred_filename[1:]

    category, fname = pred_filename.split("/")

    pred_filename = os.path.join(args.gendir, args.meshdir, pred_filename)   # 'results/ABC_10k_FKAConv_InterpAttentionKHeadsNet_None/gen_SceneNet20_test_allPts/meshes/1Kitchen/2.obj.ply'
    if os.path.splitext(pred_filename)[1] != ".ply":
        # pred_filename = pred_filename+".ply"
        pred_filename = pred_filename.replace('.txt', '.ply')

    logging.info(f"{os.getppid()} - {os.getpid()} - {category} - {fname} - {F_threshold}")

    logging.debug("Sampling source")
    # source_mesh = trimesh.load(source_filename)  # 'data/SceneNet/1Kitchen/2.obj.ply'  'data/SceneNet/Longyang/all_Cloud.ply'
    # source_pts, face_index = trimesh.sample.sample_surface(source_mesh, args.npoints)
    # source_nls = source_mesh.face_normals[face_index]
    # _, face_index = trimesh.sample.sample_surface(source_mesh, args.npoints)

    data = []         # 加载真实场景点云
    with open(source_filename, 'r') as f:
        for line in f:
            row = list(map(float, line.strip().split()))
            data.append(row)

    pos = np.array(data)
    source_pts = pos[:, :3]
    source_nls = pos[:, 3:]

    source_pts = source_pts.astype(np.float32)      # ndarray (814380,3)
    source_nls = source_nls.astype(np.float32)

    # print(source_pts)

    logging.debug("Sampling prediction")
    # # pred_mesh = trimesh.load(pred_filename) # 'results/ABC_10k_FKAConv_InterpAttentionKHeadsNet_None/gen_SceneNet20_test_allPts/meshes/1Kitchen/2.obj.ply'
    # # pred_pts, face_index = trimesh.sample.sample_surface(pred_mesh, args.npoints)


    # ****trimesh采样****
    pred_mesh = trimesh.load(pred_filename)
    pred_pts, face_index = trimesh.sample.sample_surface(pred_mesh, 4000000)
    vertices = pred_mesh.vertices

    pred_nls = pred_mesh.face_normals[face_index]
    pred_pts = pred_pts.astype(np.float32)      # ndarray (4000000,3)
    pred_nls = pred_nls.astype(np.float32)
    vertices = torch.tensor(vertices.astype(np.float32))


    face_colors = pred_mesh.visual.face_colors
    face_indices = pred_mesh.faces
    vertex_colors = np.zeros((len(pred_mesh.vertices), 4), dtype=np.uint8)
    for face_indices, face_color in zip(face_indices, face_colors):
        for vertex_index in face_indices:
            vertex_colors[vertex_index] += face_color
    vertex_colors = torch.tensor(np.clip(vertex_colors, 0, 255).astype(np.uint8)[:,:1])
    vertex_colors = torch.cat((vertices,vertex_colors), dim=1)  # (41000,4)  # 所有节点颜色

    logging.debug("point2surface")
    verts_alter_list = []
    verts_colors_list = []
    sor_pts = torch.tensor(source_pts).transpose(0, 1).unsqueeze(0)  # 原始点云
    sor_col = torch.tensor(source_nls).transpose(0, 1).unsqueeze(0)
    # vertices = vertices.transpose(0, 1).unsqueeze(0)
    for points in tqdm(torch.split(vertex_colors, 500000, dim=0), ncols=100, disable=True):
        points = points.transpose(0, 1).unsqueeze(0)
        points_col = points[:,3:,:].squeeze().unsqueeze(1) # 颜色
        points = points[:,:3,:]     # 坐标

        indices = knn(sor_pts, points, 3)
        points_indice = batch_gather(sor_pts, 2, indices).squeeze(0).permute(1, 2, 0)
        intensity_indice = batch_gather(sor_col, 2, indices).squeeze(0).permute(1, 2, 0)

        points_sum = torch.sum(points_indice, dim=1) / 3
        col = torch.sum(intensity_indice, dim=1)/3

        # points = points.transpose(1, 2).squeeze(-1).squeeze(0) # 颜色
        # with open('/home/luyue/code/POCO-main_ours_tunnel/test.txt', 'a') as f:
        #     for i in range(points.shape[0]):  # 遍历每个点
        #         x, y, z = points[i].tolist()  # 获取点的xyz坐标
        #         r = col[i].item()
        #         f.write("{:.6f} {:.6f} {:.6f} {:.6f}\n".format(x, y, z, r))

        sub_col = torch.abs(col-points_col)
        verts_alter_list.append(points_sum)
        verts_colors_list.append(sub_col)
    verts_alter = torch.cat(verts_alter_list, dim=0).squeeze(0)
    verts_colors_list = torch.cat(verts_colors_list, dim=0).squeeze(0)

    p2sdistances = torch.norm(verts_alter - vertex_colors[:,:3], dim=1, keepdim=True)

    verts_alter_array = verts_alter.numpy()
    # 构建 KD 树
    tree = KDTree(verts_alter_array)
    # 查询 source_pts 中每个点到 verts_alter 中最近邻点之间的距离
    distances, _ = tree.query(source_pts, k=1)
    max_value = np.max(distances)
    min_value = np.min(distances)
    scale1 = min_value+(max_value-min_value)/5
    scale2 = min_value + 2*(max_value - min_value) / 5


    point2surface = torch.mean(p2sdistances)
    sub_color = torch.sqrt(torch.mean(verts_colors_list))
    output_file1 = "/home/luyue/code/POCO-main_ours_tunnel/data/SceneNet100/beijing_zf_circle/all_seg_000000_out1.txt"
    output_file2 = "/home/luyue/code/POCO-main_ours_tunnel/data/SceneNet100/beijing_zf_circle/all_seg_000000_out2.txt"
    output_file3 = "/home/luyue/code/POCO-main_ours_tunnel/data/SceneNet100/beijing_zf_circle/all_seg_000000_out3.txt"
    output_file4 = "/home/luyue/code/POCO-main_ours_tunnel/data/SceneNet100/beijing_zf_circle/all_seg_000000_out4.txt"

    # indices1 = np.where((distances-point2surface.item()) > 0 and (distances-point2surface.item()) < scale1)[0]  # 蓝色
    # unqualified_pts1 = pos[indices1]
    condition1 = (distances - point2surface.item()) > 0
    condition1 = np.logical_and(condition1, (distances - point2surface.item()) < scale1)
    indices1 = np.where(condition1)[0]
    unqualified_pts1 = pos[indices1]
    color1 = np.full((unqualified_pts1.shape[0], 3), (85, 170, 255))
    with open(output_file2, 'a') as f:
        np.savetxt(output_file2, np.hstack((unqualified_pts1[:, :3], color1)), delimiter=' ', fmt='%f')

    # indices2 = np.where((distances - point2surface.item()) >= scale1 and (distances - point2surface.item()) < scale2)[0]  # 绿色
    # unqualified_pts2 = pos[indices2]
    condition2 = (distances - point2surface.item()) >= scale1
    condition2 = np.logical_and(condition2, (distances - point2surface.item()) < scale2)
    indices2 = np.where(condition2)[0]
    unqualified_pts2 = pos[indices2]
    color2 = np.full((unqualified_pts2.shape[0], 3), (0, 255, 0))
    with open(output_file3, 'a') as f:
        np.savetxt(output_file3, np.hstack((unqualified_pts2[:, :3], color2)), delimiter=' ', fmt='%f')

    indices3 = np.where((distances - point2surface.item()) >= scale2)[0]  # 红色
    unqualified_pts3 = pos[indices3]
    color3 = np.full((unqualified_pts3.shape[0], 3), (255, 0, 0))
    with open(output_file4, 'a') as f:
        np.savetxt(output_file4, np.hstack((unqualified_pts3[:, :3], color3)), delimiter=' ', fmt='%f')

    indices0 = np.where(distances < point2surface.item())[0]
    qualified_pts0 = pos[indices0]
    color4 = qualified_pts0[:, 3]  # 获取第四列作为颜色值
    color4 = np.clip(color4, 0, 255)  # 确保颜色值在 [0, 255] 范围内
    color4 = color4.reshape(-1, 1)  # 将颜色值转换为列向量
    color4 = np.tile(color4, (1, 3))  # 将颜色值扩展为形状为 (728234, 3) 的数组
    with open(output_file1, 'a') as f:
        np.savetxt(output_file1, np.hstack((qualified_pts0[:, :3], color4)), delimiter=' ', fmt='%f')


    # print(sub_color)


    # print(pred_pts)

    logging.debug("Completeness")
    # Completeness: how far are the points of gt from the prediction
    completeness, completeness_normals = distance_p2p(source_pts.copy(), source_nls.copy(), pred_pts.copy(), pred_nls.copy())



    completeness2 = completeness**2
    recall = (completeness <= F_threshold).mean()
    completeness = completeness.mean()
    completeness2 = completeness2.mean()
    completeness_normals = completeness_normals.mean()

    logging.debug("Accuracy")
    # Accuracy: how far are the points of the prediction from the gt
    accuracy, accuracy_normals = distance_p2p(pred_pts.copy(), pred_nls.copy(), source_pts.copy(), source_nls.copy())
    accuracy2 = accuracy**2
    precision = (accuracy <= F_threshold).mean()
    accuracy = accuracy.mean()
    accuracy2 = accuracy2.mean()
    accuracy_normals = accuracy_normals.mean()

    logging.debug("Chamfer and F-score")

    # Chamfer distance
    chamferL2 = 0.5 * (completeness2 + accuracy2)
    chamferL1 = 0.5 * (completeness + accuracy)

    # Normal correctness
    normals_consistency = 0.5 * (completeness_normals + accuracy_normals)

    # F-Score
    F = 2 * recall * precision / (recall + precision)

    out_dict = {
        'idx': shape_id,
        'class': category,
        'name': fname,
        'completeness': completeness,
        'accuracy': accuracy,
        'normals completeness': completeness_normals,
        'normals accuracy': accuracy_normals,
        'normals_consistency': normals_consistency,
        'completeness2': completeness2,
        'accuracy2': accuracy2,
        'chamfer-L2': chamferL2,
        'chamfer-L1': chamferL1,
        'f-score': F,
        'point2surface': point2surface,
    }
    logging.debug(f"{os.getppid()} - {os.getpid()} - {category} - {fname} - done procesing")

    return out_dict


def chunks(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Evaluate mesh algorithms.')
    parser.add_argument("--gendir", type=str, help="Path to generated data", required=True)
    parser.add_argument("--gtdir", type=str, help="Path to ground truth data", required=True)
    parser.add_argument("--meshdir", type=str, default="meshes")
    parser.add_argument("--filter", type=str, default=None)
    parser.add_argument("--npoints", type=int, default=4000000)
    parser.add_argument("--Fthreshold", type=float, default=0.02)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--logging", type=str, default="INFO")
    parser.add_argument("--num_mesh", type=int, default=None)
    args = parser.parse_args()

    logging.getLogger().setLevel(args.logging)

    eval_dataset = SceneNet(args.gtdir,
                split="test",
                filter_name=args.filter,
                num_non_manifold_points=1,
                )

    source_filenames =eval_dataset.filenames
    source_filenames = [filename.replace('.ply', '.txt') for filename in source_filenames]
    F_threshold = args.Fthreshold

    zipped_source_filenames = list(zip(source_filenames, list(range(len(source_filenames)))))
    chunked_filenames = list(chunks(zipped_source_filenames, args.threads))

    eval_dicts = []

    # for ch in chunked_filenames:
    #     with Pool(args.threads) as p:
    #         chunk_eval_dicts = p.map(partial(process_meshes, F_threshold=F_threshold), ch)
    #         eval_dicts += chunk_eval_dicts

    for ch in chunked_filenames:
        chunk_eval_dicts = []
        for filename in ch:
            chunk_eval_dicts.append(process_meshes(filename, F_threshold))
        eval_dicts += chunk_eval_dicts



    out_file = os.path.join(args.gendir, 'eval_meshes_full.pkl')
    out_file_class = os.path.join(args.gendir, 'eval_meshes.csv')

    # Create pandas dataframe and save
    eval_df = pd.DataFrame(eval_dicts)
    eval_df.set_index(['idx'], inplace=True)
    eval_df.to_pickle(out_file)

    # Create CSV file  with main statistics
    eval_df_class = eval_df.mean()
    eval_df_class.to_csv(out_file_class)

    # Print results
    print(eval_df_class)