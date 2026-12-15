#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import math
import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import os
from utils.system_utils import mkdir_p
from functools import reduce
from operator import mul
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH, SH2RGB
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

C0 = 0.28209479177387814
_APPEARANCE_CHUNK_SIZE = 65536
_QUANTILE_MAX_NUMEL = 2 ** 24  # torch.quantile refuses larger inputs


def mem_visible_subset_enabled():
    """MEM_VISIBLE_SUBSET=1 enables the GPU-memory reductions (visible-subset render, chunked appearance MLP,
    size-independent quantile, CPU-resident densification gate). Default off = original behaviour."""
    return os.environ.get("MEM_VISIBLE_SUBSET", "0") not in ("", "0")


def large_quantile(x, q):
    """torch.quantile(x, q) (linear interpolation, 1-D input, q scalar/0-dim tensor) for any input size.

    Up to 2**24 elements this *is* torch.quantile (bit-identical). Above that torch.quantile raises
    ("input tensor is too large"); there the two bracketing order statistics are taken with kthvalue and
    interpolated exactly like torch.quantile (rank = q*(n-1), lerp(below, above, rank-floor(rank))).
    """
    x = x.reshape(-1)
    if x.numel() <= _QUANTILE_MAX_NUMEL:
        return torch.quantile(x, q)
    n = x.numel()
    # rank in float64: float32 cannot resolve integer ranks above 2**24
    rank = (torch.as_tensor(q, device=x.device).double() * (n - 1)).clamp(0, n - 1)
    lo = int(rank.floor().item())
    hi = int(rank.ceil().item())
    below = torch.kthvalue(x, lo + 1).values
    above = below if hi == lo else torch.kthvalue(x, hi + 1).values
    weight = (rank - lo).to(x.dtype)
    return below.lerp(above, weight)

def _get_fourier_features(xyz: Tensor, num_features=3):
    xyz = torch.from_numpy(xyz).to(dtype=torch.float32)
    xyz = xyz - xyz.mean(dim=0, keepdim=True)
    # A flat DSM can have zero spread along an axis; keep its embedding finite.
    spread = torch.quantile(xyz.abs(), 0.97, dim=0).clamp_min(torch.finfo(xyz.dtype).eps)
    xyz = xyz / spread * 0.5 + 0.5
    freqs = torch.repeat_interleave(
        2**torch.linspace(0, num_features-1, num_features, dtype=xyz.dtype, device=xyz.device), 2)
    offsets = torch.tensor([0, 0.5 * math.pi] * num_features, dtype=xyz.dtype, device=xyz.device)
    feat = xyz[..., None] * freqs[None, None] * 2 * math.pi + offsets[None, None]
    feat = torch.sin(feat).reshape(-1, reduce(mul, feat.shape[1:]))
    return feat




class EmbeddingModel(nn.Module):
    def __init__(self, appearance_n_fourier_freqs, appearance_embedding_dim):
        super().__init__()
        # sh_coeffs = 4**2
        feat_in = 3
        self.appearance_n_fourier_freqs = appearance_n_fourier_freqs
        self.appearance_embedding_dim = appearance_embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(appearance_embedding_dim + feat_in + 6 * appearance_n_fourier_freqs, 128), # 6 = 3 dims * 2 (sin(πpk2m) and cos(πpk2m))
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, feat_in*2),
        ).to("cuda")

    def forward(self, gembedding, aembedding, color, viewdir=None):
        del viewdir  # Viewdirs interface is kept to be compatible with prev. version
        num_points = color.shape[0]
        if not mem_visible_subset_enabled() or num_points <= _APPEARANCE_CHUNK_SIZE:
            return self._forward_chunk(gembedding, aembedding, color)

        # Checkpoint the complete per-point transform: neither the concatenated
        # MLP input nor its hidden activations need to survive until backward.
        needs_grad = torch.is_grad_enabled() and (
            gembedding.requires_grad
            or aembedding.requires_grad
            or color.requires_grad
            or any(parameter.requires_grad for parameter in self.mlp.parameters())
        )
        outputs = []
        # SplitBackward joins non-overlapping gradients once. Independent
        # slices would each materialize a full point-count-sized zero gradient.
        for inputs in zip(
            gembedding.split(_APPEARANCE_CHUNK_SIZE, dim=0),
            aembedding.split(_APPEARANCE_CHUNK_SIZE, dim=0),
            color.split(_APPEARANCE_CHUNK_SIZE, dim=0),
        ):
            if needs_grad:
                output = checkpoint(
                    self._forward_chunk,
                    *inputs,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                output = self._forward_chunk(*inputs)
            outputs.append(output)
        return torch.cat(outputs, dim=0)

    def _forward_chunk(self, gembedding, aembedding, color):
        color = color.view(-1, color.shape[1] * color.shape[2]).clamp_max(1.0)
        input_color = color
        color = color[..., :3]
        inp = torch.cat((color, gembedding, aembedding), dim=-1)
        offset, mul = torch.split(self.mlp(inp) * 0.01, [color.shape[-1], color.shape[-1]], dim=-1)
        offset = torch.cat((offset / C0, torch.zeros_like(input_color[..., offset.shape[-1]:])), dim=-1)
        mul = mul.repeat(1, input_color.shape[-1] // mul.shape[-1])
        return input_color * mul + offset


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, 
                 sh_degree : int, 
                 appearance_enabled : bool,
                 appearance_n_fourier_freqs : int,
                 appearance_embedding_dim : int,
                 backend=None):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0

        self.appearance_enabled = appearance_enabled


        if appearance_enabled:
            self.appearance_n_fourier_freqs = appearance_n_fourier_freqs
            self.appearance_embedding_dim = appearance_embedding_dim
            self._embeddings = torch.empty(0)
            self.appearance_embeddings = torch.empty(0, device="cuda")
            self.appearance_mlp = EmbeddingModel(appearance_n_fourier_freqs, appearance_embedding_dim)
        else:
            self._embeddings = None
            self.appearance_embeddings = None
            self.appearance_mlp = None

        self.dsm_confidence = torch.empty(0)
        self.dsm_anchor_id = torch.empty(0, dtype=torch.long)
        self.dsm_clone_conf_scale = 0.5
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self._embeddings if self.appearance_enabled else None,
            self.appearance_embeddings if self.appearance_enabled else None,
            self.appearance_mlp if self.appearance_enabled else None,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.dsm_confidence,
            self.dsm_anchor_id,
        )
    
    def restore(self, model_args, training_args, iterative_datasets_update=False):
        xyz_gradient_accum, denom, opt_dict = self._unpack_capture(model_args)
        self.training_setup(training_args, from_scratch=False)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)  # load optimizer state
        self.assert_dsm_alignment()

    def load_from_checkpoints(self, model_args):
        self._unpack_capture(model_args)
        print("self._features_dc.shape", self._features_dc.shape)
        print("self._features_rest.shape", self._features_rest.shape)
        print("self._xyz.shape", self._xyz.shape)
        if self.appearance_enabled:
            print("self._embeddings.shape", self._embeddings.shape)
    
    def freeze_params(self):
        self._xyz.requires_grad = False
        self._features_dc.requires_grad = False
        self._features_rest.requires_grad = False
        self._scaling.requires_grad = False
        self._rotation.requires_grad = False
        self._opacity.requires_grad = False
        if self.appearance_enabled:
            self._embeddings.requires_grad = False
            self.appearance_embeddings.requires_grad = False
            for param in self.appearance_mlp.parameters():
                param.requires_grad = False

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_scaling_with_3D_filter(self):
        scales = self.get_scaling
        
        scales = torch.square(scales) + torch.square(self.filter_3D)
        scales = torch.sqrt(scales)
        return scales
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_embedding(self):
        return self._embeddings
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_opacity_with_3D_filter(self):
        opacity = self.opacity_activation(self._opacity)
        # apply 3D filter
        scales = self.get_scaling
        
        scales_square = torch.square(scales)
        det1 = scales_square.prod(dim=1)
        
        scales_after_square = scales_square + torch.square(self.filter_3D) 
        det2 = scales_after_square.prod(dim=1) 
        coef = torch.sqrt(det1 / det2)
        return opacity * coef[..., None]

    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    @torch.no_grad()
    def compute_3D_filter(self, cameras):
        print("Computing 3D filter")
        #TODO consider focal length and image width
        xyz = self.get_xyz.double()
        # create a copy of xyz to store the distance
        distance = torch.ones((xyz.shape[0]), device=xyz.device, dtype=torch.float64) * 1e8
        valid_points = torch.zeros((xyz.shape[0]), device=xyz.device, dtype=torch.bool)
        
        # we should use the focal length of the highest resolution camera
        focal_length = 0.
        for camera in cameras:

            # transform points to camera space
            R = torch.tensor(camera.R, device=xyz.device, dtype=torch.float64)
            T = torch.tensor(camera.T, device=xyz.device, dtype=torch.float64)
             # R is stored transposed due to 'glm' in CUDA code so we don't neet transopse here
            xyz_cam = xyz @ R + T[None, :]
            
            xyz_to_cam = torch.norm(xyz_cam, dim=1)
            
            # project to screen space
            valid_depth = xyz_cam[:, 2] > 0.2
            
            
            x, y, z = xyz_cam[:, 0], xyz_cam[:, 1], xyz_cam[:, 2]
            z = torch.clamp(z, min=0.001)
            
            # cx = (cx - width / 2) / width * 2
            cx_ori = camera.cx / 2 * camera.image_width + camera.image_width / 2
            cy_ori = camera.cy / 2 * camera.image_height + camera.image_height / 2
            x = x / z * camera.focal_x + cx_ori
            y = y / z * camera.focal_y + cy_ori
            
            # in_screen = torch.logical_and(torch.logical_and(x >= 0, x < camera.image_width), torch.logical_and(y >= 0, y < camera.image_height))
            
            in_screen = torch.logical_and(torch.logical_and(x >= -0.15 * camera.image_width, x <= camera.image_width * 1.15), torch.logical_and(y >= -0.15 * camera.image_height, y <= 1.15 * camera.image_height))
            
        
            valid = torch.logical_and(valid_depth, in_screen)
            
            # distance[valid] = torch.min(distance[valid], xyz_to_cam[valid])
            distance[valid] = torch.min(distance[valid], z[valid])
            valid_points = torch.logical_or(valid_points, valid)
            if focal_length < camera.focal_x:
                focal_length = camera.focal_x
        
        distance[~valid_points] = distance[valid_points].max()
        
        #TODO remove hard coded value
        #TODO box to gaussian transform
        filter_3D = distance / focal_length * (0.2 ** 0.5)
        # filter_3D = distance / focal_length * 0.0  # TODO: disable 3D filter
        # convert to float32
        self.filter_3D = filter_3D[..., None]
        
    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, dsm_meta=None):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1
        # TODO: make this a parameter
        # Default: 0.1
        # Satellite: 0.5
        opacities = inverse_sigmoid(0.5 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        n = fused_point_cloud.shape[0]
        if dsm_meta is not None:
            is_dsm = torch.tensor(dsm_meta["is_dsm"], device="cuda")
            tang = float(dsm_meta.get("tangent_scale", 0.5))
            nsc = float(dsm_meta.get("normal_scale", 0.2))
            scales = scales.clone()
            scales[is_dsm] = torch.log(torch.tensor([tang, tang, nsc], device="cuda"))
            rots = rots.clone()
            rots[is_dsm] = torch.tensor(dsm_meta["rotations"], device="cuda")[is_dsm]
            self.dsm_confidence = torch.tensor(dsm_meta["confidence"], device="cuda", dtype=torch.float32)
            self.dsm_anchor_id = torch.tensor(dsm_meta["anchor_id"], device="cuda", dtype=torch.long)
            self.dsm_clone_conf_scale = float(dsm_meta.get("clone_conf_scale", 0.5))
        else:
            self.dsm_confidence = torch.zeros(n, device="cuda")
            self.dsm_anchor_id = torch.full((n,), -1, device="cuda", dtype=torch.long)

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        print(self._xyz.shape)
        print(self._features_dc.shape)


        if self.appearance_enabled:
            self._embeddings = nn.Parameter(torch.zeros((self.get_xyz.shape[0], 6*self.appearance_n_fourier_freqs), device="cuda").requires_grad_(True))
            embeddings = _get_fourier_features(pcd.points, num_features=self.appearance_n_fourier_freqs)
            embeddings.add_(torch.randn_like(embeddings) * 0.0001)
            self._embeddings.data.copy_(embeddings)

    def training_setup(self, training_args, num_train_cameras=0, from_scratch=True):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs_max = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        #  Per image appearance
        if self.appearance_enabled:
            # test if self.appearance_embeddings is not nn.Parameter
            if from_scratch:
                print("Creating appearance embeddings")
                self.appearance_embeddings.resize_((num_train_cameras, self.appearance_embedding_dim))
                self.appearance_embeddings.data.normal_(0, 0.01)  # initialize with gaussian distribution 
                self.appearance_embeddings = nn.Parameter(self.appearance_embeddings.requires_grad_(True))
    
            l.append({'params': [self.appearance_embeddings], 'lr': training_args.appearance_embedding_lr, "name": "appearance_embeddings", "weight_decay": training_args.appearance_embedding_regularization})
            l.append({'params': [self._embeddings], 'lr': training_args.embedding_lr, "name": "embeddings"})
            l.append({'params': list(self.appearance_mlp.parameters()), 'lr': training_args.appearance_mlp_lr, "name": "appearance_mlp"})        

            


        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        if from_scratch:
            self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                        lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                        lr_delay_mult=training_args.position_lr_delay_mult,
                                                        max_steps=training_args.position_lr_max_steps)
        else:
            self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                        lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                        lr_delay_mult=training_args.position_lr_delay_mult,
                                                        max_steps=training_args.idu_position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self, exclude_filter=False):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        if not exclude_filter:
            l.append('filter_3D')
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        filter_3D = self.filter_3D.detach().cpu().numpy()
        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, filter_3D), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def save_fused_ply(self, path, color_mapped=False):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        print(xyz.shape)
        normals = np.zeros_like(xyz)
        
        if self.appearance_enabled and color_mapped:
            # apply color mapping
            print("Applying color mapping")
            uid = min(self.appearance_embeddings.shape[0]-1, 6)
            embedding = self.appearance_embeddings[uid] # take the first embedding
            # embedding = torch.mean(self.appearance_embeddings, dim=0)
            print(embedding)
            embedding_expanded = embedding[None].repeat(self._xyz.shape[0], 1)
            assert self.appearance_mlp is not None
            assert self._embeddings is not None
            colors_toned = self.appearance_mlp(self._embeddings, embedding_expanded, self.get_features).clamp_max(1.0)

            shdim = (self.max_sh_degree + 1) ** 2
            colors_toned = colors_toned.view(-1, shdim, 3).contiguous().clamp_max(1.0)
            f_dc = colors_toned[:, :1, :]
            f_rest = colors_toned[:, 1:, :]
            f_dc = f_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().clamp_max(1.0).numpy()
            f_rest = f_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().clamp_max(1.0).numpy()
            print(f_dc.shape, f_rest.shape)
        else:
            print("No color mapping")
            f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        # fuse opacity and scale
        current_opacity_with_filter = self.get_opacity_with_3D_filter
        opacities = inverse_sigmoid(current_opacity_with_filter).detach().cpu().numpy()
        scale = self.scaling_inverse_activation(self.get_scaling_with_3D_filter).detach().cpu().numpy()
        
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes(exclude_filter=True)]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        # reset opacity to by considering 3D filter
        current_opacity_with_filter = self.get_opacity_with_3D_filter
        opacities_new = torch.min(current_opacity_with_filter, torch.ones_like(current_opacity_with_filter)*0.01)
        
        # apply 3D filter
        scales = self.get_scaling
        
        scales_square = torch.square(scales)
        det1 = scales_square.prod(dim=1)
        
        scales_after_square = scales_square + torch.square(self.filter_3D) 
        det2 = scales_after_square.prod(dim=1) 
        coef = torch.sqrt(det1 / det2)
        opacities_new = opacities_new / coef[..., None]
        opacities_new = inverse_sigmoid(opacities_new)

        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        filter_3D = np.asarray(plydata.elements[0]["filter_3D"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        # self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        # self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        # self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        # self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        # self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        # self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))
        self.filter_3D = torch.tensor(filter_3D, dtype=torch.float, device="cuda")

        self.active_sh_degree = self.max_sh_degree
        self.dsm_confidence = torch.zeros(len(self._xyz), device=self._xyz.device)
        self.dsm_anchor_id = torch.full((len(self._xyz),), -1, device=self._xyz.device, dtype=torch.long)

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in ["appearance_mlp", "appearance_embeddings"]:
                continue
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.appearance_enabled:
            self._embeddings = optimizable_tensors["embeddings"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[valid_points_mask]
        self.xyz_gradient_accum_abs_max = self.xyz_gradient_accum_abs_max[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        if getattr(self, "hp_accum", None) is not None and self.hp_accum.shape[0] == valid_points_mask.shape[0]:
            self.hp_accum = self.hp_accum[valid_points_mask]
            self.hp_denom = self.hp_denom[valid_points_mask]
        if self.dsm_confidence.numel():
            self.dsm_confidence = self.dsm_confidence[valid_points_mask]
            self.dsm_anchor_id = self.dsm_anchor_id[valid_points_mask]
        self.assert_dsm_alignment()

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] not in tensors_dict:
                continue
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_embeddings):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation,
        "embeddings": new_embeddings}


        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.appearance_enabled:
            self._embeddings = optimizable_tensors["embeddings"]

        #TODO Maybe we don't need to reset the value, it's better to use moving average instead of reset the value
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs_max = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        if getattr(self, "hp_accum", None) is not None:
            self.hp_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
            self.hp_denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

    def densify_and_split(self, grads, grad_threshold, grads_abs, grad_abs_threshold, scene_extent, N=2,
                          extra=None, radii=None, screen_px=0.0, gate=None):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        padded_grad_abs = torch.zeros((n_init_points), device="cuda")
        padded_grad_abs[:grads_abs.shape[0]] = grads_abs.squeeze()
        selected_pts_mask_abs = torch.where(padded_grad_abs >= grad_abs_threshold, True, False)
        selected_pts_mask = torch.logical_or(selected_pts_mask, selected_pts_mask_abs)
        if extra is not None:  # DENS_* diagnostic selection (padded: points cloned this round are not split)
            padded_extra = torch.zeros((n_init_points), device="cuda", dtype=torch.bool)
            padded_extra[:extra.shape[0]] = extra
            if gate is not None:  # DENS_GATE: extra selection only for gated-in Gaussians
                padded_gate = torch.zeros((n_init_points), device="cuda", dtype=torch.bool)
                padded_gate[:gate.shape[0]] = gate
                selected_all = torch.logical_or(selected_pts_mask, padded_extra)
                selected_pts_mask = torch.logical_or(selected_pts_mask, padded_extra & (padded_gate if os.environ.get("DENS_GATE_SPLIT_ONLY", "0") in ("", "0") else torch.ones_like(padded_gate)))
            else:
                selected_pts_mask = torch.logical_or(selected_pts_mask, padded_extra)
        world_big = torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent
        if screen_px > 0:      # DENS_SCREEN_SPLIT_PX: split by max screen radius in the window
            padded_r = torch.zeros((n_init_points), device="cuda")
            padded_r[:radii.shape[0]] = radii
            big = padded_r >= screen_px
            if gate is not None:  # gated-out Gaussians fall back to the original world-size rule
                nogate_split = torch.logical_and(selected_all, big)
                big = torch.where(padded_gate, big, world_big)
        else:
            big = world_big
        selected_pts_mask = torch.logical_and(selected_pts_mask, big)
        if screen_px > 0 and gate is not None:
            self._dens_gate_split = (int(nogate_split.sum()), int((nogate_split & ~selected_pts_mask).sum()), int(selected_pts_mask.sum()))

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        if self.appearance_enabled:
            new_embeddings = self._embeddings[selected_pts_mask].repeat(N,1)
        else:
            new_embeddings = None

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_embeddings)

        self._append_dsm_split(selected_pts_mask, N)
        self.assert_dsm_alignment()
        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, grads_abs, grad_abs_threshold, scene_extent,
                          extra=None, radii=None, screen_px=0.0, gate=None):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask_abs = torch.where(torch.norm(grads_abs, dim=-1) >= grad_abs_threshold, True, False)
        selected_pts_mask = torch.logical_or(selected_pts_mask, selected_pts_mask_abs)
        if extra is not None:
            if gate is not None:
                selected_all = torch.logical_or(selected_pts_mask, extra)
                selected_pts_mask = torch.logical_or(selected_pts_mask, extra & (gate if os.environ.get("DENS_GATE_SPLIT_ONLY", "0") in ("", "0") else torch.ones_like(gate)))
            else:
                selected_pts_mask = torch.logical_or(selected_pts_mask, extra)
        world_small = torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent
        if screen_px > 0:
            small = radii < screen_px
            if gate is not None:
                nogate_clone = torch.logical_and(selected_all, small)
                small = torch.where(gate, small, world_small)
        else:
            small = world_small
        selected_pts_mask = torch.logical_and(selected_pts_mask, small)
        if screen_px > 0 and gate is not None:
            self._dens_gate_clone = (int(nogate_clone.sum()), int((nogate_clone & ~selected_pts_mask).sum()), int(selected_pts_mask.sum()))
        self._dens_last_clone = int(selected_pts_mask.sum())
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        if self.appearance_enabled:
            new_embeddings = self._embeddings[selected_pts_mask]
        else:
            new_embeddings = None

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_embeddings)
        self._append_dsm_clone(selected_pts_mask)
        self.assert_dsm_alignment()

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        grads_abs = self.xyz_gradient_accum_abs / self.denom
        grads_abs[grads_abs.isnan()] = 0.0
        
        # Check if grads_abs is not empty and contains valid values
        if grads_abs.numel() > 0 and not torch.isinf(grads_abs).any() and not torch.isnan(grads_abs).any():
            ratio = (torch.norm(grads, dim=-1) >= max_grad).float().mean()
            if mem_visible_subset_enabled():
                # no try/except: torch.quantile's 2**24 element limit used to be swallowed here (Q=0.99 silently
                # disabled abs-grad selection above 16.7M Gaussians); large_quantile has no size limit.
                Q = large_quantile(grads_abs.reshape(-1), 1 - ratio)
            else:
                try:
                    Q = torch.quantile(grads_abs.reshape(-1), 1 - ratio)
                except Exception as e:
                    print("Warning: grads_abs tensor is empty or contains invalid values. Skipping quantile calculation.")
                    Q = 0.99
        else:
            print("Warning: grads_abs tensor is empty or contains invalid values. Skipping quantile calculation.")
            Q = 0.99  # or some default value

        before = self._xyz.shape[0]
        extra, radii, screen_px, capped, gate = self._dens_diag_selection()
        if capped:  # DENS_MAX_POINTS reached: select nothing (postfix still resets the window stats)
            max_grad, Q, extra = float("inf"), float("inf"), None
        self.densify_and_clone(grads, max_grad, grads_abs, Q, extent, extra=extra, radii=radii, screen_px=screen_px, gate=gate)
        clone = self._xyz.shape[0]
        self.densify_and_split(grads, max_grad, grads_abs, Q, extent, extra=extra, radii=radii, screen_px=screen_px, gate=gate)
        split = self._xyz.shape[0]
        if extra is not None or screen_px > 0 or capped:
            print(f"DENS: n={before} extra={0 if extra is None else int(extra.sum())} "
                  f"clone={clone - before} split_new={split - clone} capped={capped}")
            if gate is not None:
                print(f"DENSGATE: gate_ok={float(gate.float().mean()):.4f} n_gate_ok={int(gate.sum())} "
                      f"clone(ungated_rule,blocked,final)={getattr(self, '_dens_gate_clone', None)} "
                      f"split(ungated_rule,blocked,final)={getattr(self, '_dens_gate_split', None)} "
                      f"extra_pre={self._dens_extra_pre} extra_gated={0 if extra is None else int((extra & (gate if os.environ.get('DENS_GATE_SPLIT_ONLY', '0') in ('', '0') else torch.ones_like(gate))).sum())}")
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
            # prune_mask = torch.logical_or(prune_mask, big_points_vs)

        print(f"Pruning {prune_mask.sum().item()} points out of {self._xyz.shape[0]} points")
        self.prune_points(prune_mask)
        prune = self._xyz.shape[0]
        # torch.cuda.empty_cache()
        return clone - before, split - clone, split - prune

    @staticmethod
    def _top_fraction(values, valid, frac):
        """Boolean mask of the top `frac` of values among `valid` (sort-based; no torch.quantile size limit)."""
        sel = torch.zeros_like(valid)
        v = values[valid]
        if frac <= 0 or v.numel() == 0:
            return sel
        k = max(1, int(round(frac * v.numel())))
        thr = torch.topk(v, k, sorted=False).values.min()
        return valid & (values >= thr) & (values > 0)

    def _dens_diag_selection(self):
        """Diagnostic densification options (gs_capacity follow-up, 2026-11-14); all off unless env vars are set.
        DENS_MAXGRAD_FRAC: also select the top fraction by per-view max abs view-space gradient.
        DENS_HP_FRAC: also select the top fraction by mean high-pass-residual gradient on SR tiles.
        DENS_SCREEN_SPLIT_PX: split when the window max screen radius >= this, clone otherwise.
        DENS_MAX_POINTS: stop adding points once the model has this many."""
        f_max = float(os.environ.get("DENS_MAXGRAD_FRAC", "0") or 0)
        f_hp = float(os.environ.get("DENS_HP_FRAC", "0") or 0)
        screen_px = float(os.environ.get("DENS_SCREEN_SPLIT_PX", "0") or 0)
        cap = int(float(os.environ.get("DENS_MAX_POINTS", "0") or 0))
        n = self._xyz.shape[0]
        capped = bool(cap and n >= cap)
        extra = None
        seen = self.denom.squeeze(-1) > 0
        if f_max > 0:
            extra = self._top_fraction(self.xyz_gradient_accum_abs_max.squeeze(-1), seen, f_max)
        if f_hp > 0 and getattr(self, "hp_accum", None) is not None and self.hp_accum.shape[0] == n:
            hseen = self.hp_denom.squeeze(-1) > 0
            hv = (self.hp_accum / self.hp_denom.clamp_min(1)).squeeze(-1)
            sel = self._top_fraction(hv, hseen, f_hp)
            extra = sel if extra is None else (extra | sel)
        radii = self.max_radii2D.clone() if screen_px > 0 else None
        gate = None
        if os.environ.get("DENS_GATE_FILE") and not capped and extra is not None and screen_px > 0 and (float(os.environ.get("DENS_GATE_OBS_K", "0") or 0) > 0
                                                              or float(os.environ.get("DENS_GATE_AGREE_TAU", "0") or 0) > 0):
            from scene.obs_gate import gate_mask  # DENS_GATE_*: observation / agreement gate
            gate, _ = gate_mask(self._xyz)
            self._dens_extra_pre = 0 if extra is None else int(extra.sum())
        return extra, radii, screen_px, capped, gate

    def add_hp_stats(self, grad, update_filter):
        n = self._xyz.shape[0]
        if getattr(self, "hp_accum", None) is None or self.hp_accum.shape[0] != n:
            self.hp_accum = torch.zeros((n, 1), device="cuda")
            self.hp_denom = torch.zeros((n, 1), device="cuda")
        self.hp_accum[update_filter] += torch.norm(grad[update_filter, 2:], dim=-1, keepdim=True)
        self.hp_denom[update_filter] += 1

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        #TODO maybe use max instead of average
        self.xyz_gradient_accum_abs[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,2:], dim=-1, keepdim=True)
        self.xyz_gradient_accum_abs_max[update_filter] = torch.max(self.xyz_gradient_accum_abs_max[update_filter], torch.norm(viewspace_point_tensor.grad[update_filter,2:], dim=-1, keepdim=True))
        self.denom[update_filter] += 1


    def prune_by_radius(self, radius: float):
        """
        Prunes Gaussian points by setting the opacity of those outside a given radius
        (from the origin 0,0,0) to a very low value, effectively making them invisible.

        Args:
            radius (float): The maximum distance from the origin for a point to remain visible.
        """
        if self._xyz.shape[0] == 0:
            print("No points to prune (Gaussian model is empty).")
            return

        # Calculate the L2 norm (distance from origin) for each point in self._xyz
        # Using .detach() as this operation is for pruning, not for gradient computation through _xyz
        distances = torch.norm(self._xyz.detach(), dim=1)

        # Create a boolean mask for points where distance > radius
        prune_mask = distances > radius

        if prune_mask.any():
            num_to_prune = prune_mask.sum().item()
            
            # Determine the logit value that corresponds to a near-zero opacity (e.g., 1e-8)
            # self.inverse_opacity_activation is typically inverse_sigmoid
            epsilon = 1e-8 
            # Ensure correct dtype and device for the epsilon tensor passed to inverse_opacity_activation
            near_zero_logit_opacity = self.inverse_opacity_activation(
                torch.tensor(epsilon, device=self._opacity.device, dtype=self._opacity.dtype)
            )
            
            # Modify self._opacity.data directly for the masked points
            # This is done within torch.no_grad() to ensure the operation is not tracked by autograd
            # and does not affect optimizer states directly for this specific change.
            with torch.no_grad():
                self._opacity.data[prune_mask] = near_zero_logit_opacity
            
            print(f"Set opacity to near zero for {num_to_prune} points outside radius {radius}.")
        else:
            print(f"No points found outside radius {radius} to prune by opacity.")

    def _unpack_capture(self, model_args):
        payload = model_args if isinstance(model_args, dict) else None
        if isinstance(model_args, dict):
            if model_args.get('stage1_dsm_version') != 1:
                raise ValueError('Unsupported DSM checkpoint version')
            self.dsm_clone_conf_scale = model_args['clone_conf_scale']
            model_args = model_args['model_state']
        if len(model_args) >= 17:
            (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                self._embeddings,
                self.appearance_embeddings,
                self.appearance_mlp,
                self.max_radii2D,
                xyz_gradient_accum,
                denom,
                opt_dict,
                self.spatial_lr_scale,
                self.dsm_confidence,
                self.dsm_anchor_id,
            ) = model_args[:17]
        else:
            (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                self._embeddings,
                self.appearance_embeddings,
                self.appearance_mlp,
                self.max_radii2D,
                xyz_gradient_accum,
                denom,
                opt_dict,
                self.spatial_lr_scale,
            ) = model_args
            n = self._xyz.shape[0]
            self.dsm_confidence = torch.zeros(n, device=self._xyz.device)
            self.dsm_anchor_id = torch.full((n,), -1, device=self._xyz.device, dtype=torch.long)
        if payload:
            for key, value in payload.get('model_aux', {}).items():
                setattr(self, key, value.to(self._xyz.device))
        self.assert_dsm_alignment()
        return xyz_gradient_accum, denom, opt_dict

    def _append_dsm_clone(self, selected_pts_mask):
        if self.dsm_confidence.numel() == 0:
            return
        new_conf = self.dsm_confidence[selected_pts_mask] * self.dsm_clone_conf_scale
        new_aid = self.dsm_anchor_id[selected_pts_mask]
        self.dsm_confidence = torch.cat([self.dsm_confidence, new_conf], dim=0)
        self.dsm_anchor_id = torch.cat([self.dsm_anchor_id, new_aid], dim=0)

    def _append_dsm_split(self, selected_pts_mask, N):
        if self.dsm_confidence.numel() == 0:
            return
        parent_conf = self.dsm_confidence[selected_pts_mask]
        parent_aid = self.dsm_anchor_id[selected_pts_mask]
        chunks = []
        for i in range(N):
            chunks.append(parent_conf if i == 0 else parent_conf * self.dsm_clone_conf_scale)
        self.dsm_confidence = torch.cat([self.dsm_confidence, *chunks], dim=0)
        self.dsm_anchor_id = torch.cat([self.dsm_anchor_id, parent_aid.repeat(N)], dim=0)

    def save_dsm_state(self, path):
        if self.dsm_confidence.numel() == 0:
            return
        mkdir_p(os.path.dirname(path))
        np.savez_compressed(
            path,
            confidence=self.dsm_confidence.detach().cpu().numpy(),
            anchor_id=self.dsm_anchor_id.detach().cpu().numpy(),
            clone_conf_scale=np.array(self.dsm_clone_conf_scale),
        )

    def load_dsm_state(self, path):
        data = np.load(path)
        device = self._xyz.device if self._xyz.numel() else "cuda"
        self.dsm_confidence = torch.tensor(data["confidence"], device=device, dtype=torch.float32)
        self.dsm_anchor_id = torch.tensor(data["anchor_id"], device=device, dtype=torch.long)
        self.dsm_clone_conf_scale = float(data['clone_conf_scale']) if 'clone_conf_scale' in data else 0.5
        self.assert_dsm_alignment()

    def assert_dsm_alignment(self):
        n = len(self._xyz)
        if len(self.dsm_confidence) != n or len(self.dsm_anchor_id) != n:
            raise RuntimeError('DSM prior tensors are not aligned with Gaussian rows')
