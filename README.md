
# End-to-End 3D reconstruction of subway tunnel scene via local feature aggregation

by: Yue Lu, Haili Sun*, Zhenxin Zhang*, Ruofei Zhong, Xiaoxu Ren, Mingze Sun 

---
## Abstract
> 3D reconstruction of tunnels holds significant importance for tunnel digital management. Existing approaches, including tunnel BIM modeling and deep learning methods, often exhibit inefficiencies and fail to capture scene realism. In the study, an end-to-end tunnel 3D reconstruction method is proposed to generate detailed tunnel models rich in texture information by learning from raw point cloud features. First, a tunnel feature pointwise extraction block is introduced, effectively extracting deep potential features from the global point cloud. Next, a voxel feature enhancement block is implemented to aggregate local features by learning the potential features of local point clouds. This process allows us to extract information about voxel occupancy and color. Subsequently, iso-surfaces are extracted from the voxels, and a tunnel surface fitting optimization is devised to approximate the iso-surfaces to the original point clouds, enhancing the overall reconstruction accuracy. Lastly, a novel loss function is designed that incorporates texture information to faithfully reproduce the tunnel's internal structure and surface texture. The method is validated using tunnel point cloud data acquired through mobile LiDAR equipment. The results demonstrate significant improvements over state-of-the-art 3D reconstruction methods currently available in open-source methods for the ShapeNet dataset. Specifically, our method exhibits a 21.9% increase in F1-score accuracy and a reduction of 0.85 cm in chamfer distance. Our approach also shows robust performance in reconstructing tunnels with various structures, maintaining accuracy between 95% and 98%. Moreover, the end-to-end model structure facilitates the automatic generation of reconstruction results, enhancing reconstruction efficiency. The incorporation of texture information further enhances scene realism. As a result, our proposed method offers distinct advantages for the reconstruction of real tunnel scenes. It contributes to the digital replication and visualization monitoring of tunnel environments, with significant potential for applications in engineering inspection.

---
## Citation

```
...
```

---
## Installation

The code was used with Ubuntu, Python 3.7.10, Cuda 11.1 and Pytorch 1.8.1

### Installing APT packages

```
apt-get install libgl1-mesa-glx libopenblas-dev
```

### Creating a conda environement

If you want to run the code in a conda environment, you can create one with Python 3.7.10 and CudaToolKit 11.1 using:

```
conda env create -f environment.yml
conda activate tunnelrec
```

### Installing dependencies

```
pip install -r requirements.txt
```

### Building the triangle hash module (from ConvONet)

This module is used for score computation

```
python setup.py build_ext --inplace
```
---
## Data

### SyntheticRooms ([Occupancy Network](https://github.com/autonomousvision/convolutional_occupancy_networks) pre-processing)

We use the SyntheticRooms dataset as created by [Occupancy Networks](https://github.com/autonomousvision/convolutional_occupancy_networks). Please refer to original repository for downloading the data.

It should be placed in the folder `data/synthetic_room_dataset`.

---
## Training

```bash

# train on SyntheticRooms
python train.py --config configs/config_synthetic.yaml

```

---
## Generation

### SyntheticRooms

```bash
python generate.py --config results/SyntheticRooms_None_FKAConv_InterpAttentionKHeadsNet_None/config.yaml --gen_resolution_global 256 --num_mesh 1
```

---
## Evaluation

### SyntheticRooms

```bash
python eval_meshes.py --gendir results/SyntheticRooms_None_FKAConv_InterpAttentionKHeadsNet_None/gen_SyntheticRooms_test_10000/ --meshdir meshes --dataset SyntheticRooms --split test --gtdir data/synthetic_room_dataset 
```

