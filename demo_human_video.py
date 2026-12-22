# Copyright (c) Meta Platforms, Inc. and affiliates.

import argparse
import json
import pickle
import sys
import os
import time

# Add parent directory to path
parent_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, parent_dir)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from notebook.utils import (
    setup_sam_3d_body, setup_visualizer,
    visualize_2d_results, visualize_3d_mesh, save_mesh_results,
    process_image_with_mask
)
from tools.vis_utils import visualize_sample_together
from tools.vis_utils import visualize_sample_together_cam
from mocap.utils.pose_protocol import prepare_publish_pose
from mocap.core.multiview_mhr2smpl import MultiViewFusionRunner
from scipy.spatial.transform import Rotation

# ============ Quantitative Evaluation Tools ============
def procrustes_align(S1, S2):
    """Procrustes alignment: align S1 to S2."""
    mu1, mu2 = S1.mean(0), S2.mean(0)
    X1, X2 = S1 - mu1, S2 - mu2
    var1 = (X1**2).sum()
    U, s, Vt = np.linalg.svd(X1.T @ X2)
    Z = np.eye(3)
    Z[-1, -1] = np.sign(np.linalg.det(U @ Vt))
    R = Vt.T @ Z @ U.T
    scale = s.sum() / var1
    return scale * (S1 @ R.T) + (mu2 - scale * (R @ mu1))


def compute_mpjpe(pred, gt):
    """Mean Per Joint Position Error (mm)."""
    return float(np.sqrt(((pred - gt)**2).sum(1)).mean() * 1000)


def compute_pa_mpjpe(pred, gt):
    """Procrustes-Aligned MPJPE (mm)."""
    return compute_mpjpe(procrustes_align(pred, gt), gt)


def compute_pve(pred_verts, gt_verts):
    """Per Vertex Error (mm)."""
    return float(np.sqrt(((pred_verts - gt_verts)**2).sum(1)).mean() * 1000)


def load_gt_smplx_params(gt_path):
    """Load GT SMPL-X parameters from pkl or npz file."""
    if gt_path.endswith('.pkl'):
        with open(gt_path, 'rb') as f:
            params = pickle.load(f)
    elif gt_path.endswith('.npz'):
        params = dict(np.load(gt_path, allow_pickle=True))
    else:
        raise ValueError(f"Unsupported GT file format: {gt_path}")
    return params


def get_smpl_pose(pred_outputs,converter,smpl_model,device):
    for pid, pred in enumerate(pred_outputs):
        # Prepare pred MHR vertices: flip Y,Z, add cam_t, scale
        pred_verts_raw = pred['pred_vertices'].copy()
        pred_verts_raw[:, [1, 2]] *= -1
        pred_cam_t = pred['pred_cam_t'].copy()
        pred_cam_t[[1, 2]] *= -1
        pred_verts_mhr = (pred_verts_raw + pred_cam_t[None, :]) * 100.0

        # MHR -> SMPL conversion
        pred_verts_tensor = torch.tensor(pred_verts_mhr).float().unsqueeze(0)
        pred_result = converter.convert_mhr2smpl(
            mhr_vertices=pred_verts_tensor,
            return_smpl_parameters=True,
            return_smpl_vertices=True,
            batch_size=1,
        )
        pred_params = pred_result.result_parameters

        # Compute pred joints with global_orient=0
        with torch.no_grad():
            pred_output = smpl_model(
                betas=pred_params['betas'].float().to(device),
                body_pose=pred_params['body_pose'].float().to(device),
                global_orient=torch.zeros(1, 3).float().to(device),
            )
            pred_joints = pred_output.joints[:, :24].cpu().numpy()[0]
            pred_verts_canonical = pred_output.vertices.cpu().numpy()[0]

        pred_j24 = pred_joints - pred_joints[0:1]
    return pred_output,pred_verts_canonical,pred_joints,pred_j24


def _compute_body_quat(global_rot):
        global_rot = np.asarray(global_rot, dtype=np.float64).reshape(3)
        rot = Rotation.from_euler("ZYX", global_rot)
        x180 = Rotation.from_euler("x", 180.0, degrees=True)
        return (x180 * rot).as_quat().astype(np.float64)


def compute_metrics_with_conversion(pred_outputs, gt_smplx_params, converter, smpl_model, device):
    """
    Compute MPJPE, PA-MPJPE, PVE using MHR -> SMPL conversion.

    Args:
        pred_outputs: List of prediction dicts from estimator
        gt_smplx_params: GT SMPL-X parameters dict
        converter: MHR->SMPL Conversion object
        smpl_model: SMPL model
        device: torch device

    Returns:
        Dict of per-person metrics
    """
    all_metrics = []

    for pid, pred in enumerate(pred_outputs):
        # Prepare pred MHR vertices: flip Y,Z, add cam_t, scale
        pred_verts_raw = pred['pred_vertices'].copy()
        pred_verts_raw[:, [1, 2]] *= -1
        pred_cam_t = pred['pred_cam_t'].copy()
        pred_cam_t[[1, 2]] *= -1
        pred_verts_mhr = (pred_verts_raw + pred_cam_t[None, :]) * 100.0

        # MHR -> SMPL conversion
        pred_verts_tensor = torch.tensor(pred_verts_mhr).float().unsqueeze(0)
        pred_result = converter.convert_mhr2smpl(
            mhr_vertices=pred_verts_tensor,
            return_smpl_parameters=True,
            return_smpl_vertices=True,
            batch_size=1,
        )
        pred_params = pred_result.result_parameters

        # Compute pred joints with global_orient=0
        with torch.no_grad():
            pred_output = smpl_model(
                betas=pred_params['betas'].float().to(device),
                body_pose=pred_params['body_pose'].float().to(device),
                global_orient=torch.zeros(1, 3).float().to(device),
            )
            pred_joints = pred_output.joints[:, :24].cpu().numpy()[0]
            pred_verts_canonical = pred_output.vertices.cpu().numpy()[0]

        # Prepare GT: SMPL-X body_pose -> SMPL body_pose
        gt_betas = np.array(gt_smplx_params['betas']).squeeze()
        gt_body_pose_smplx = np.array(gt_smplx_params['body_pose']).squeeze()
        gt_global_orient = np.array(gt_smplx_params['global_orient']).squeeze()
        gt_body_pose_smpl = np.zeros(69)
        gt_body_pose_smpl[:len(gt_body_pose_smplx)] = gt_body_pose_smplx

        # Compute GT joints with global_orient=0
        with torch.no_grad():
            gt_output = smpl_model(
                betas=torch.tensor(gt_betas).float().unsqueeze(0).to(device),
                body_pose=torch.tensor(gt_body_pose_smpl).float().unsqueeze(0).to(device),
                global_orient=torch.zeros(1, 3).float().to(device),
            )
            gt_joints = gt_output.joints[:, :24].cpu().numpy()[0]
            gt_verts = gt_output.vertices.cpu().numpy()[0]

        # Root-relative joints
        pred_j24 = pred_joints - pred_joints[0:1]
        gt_j24 = gt_joints - gt_joints[0:1]

        # Compute metrics
        m = compute_mpjpe(pred_j24, gt_j24)
        pa = compute_pa_mpjpe(pred_j24, gt_j24)
        pv = compute_pve(
            pred_verts_canonical - pred_verts_canonical.mean(0),
            gt_verts - gt_verts.mean(0)
        )

        all_metrics.append({
            'person_id': pid,
            'MPJPE_mm': round(m, 2),
            'PA-MPJPE_mm': round(pa, 2),
            'PVE_mm': round(pv, 2),
        })

    return all_metrics


# ============ Timing Tools ============
class TimingStats:
    """Collect and summarize timing statistics"""
    def __init__(self):
        self.timings = {}

    def add(self, name, duration):
        self.timings[name] = duration

    def print_summary(self):
        print("\n" + "=" * 70)
        print("TIMING SUMMARY")
        print("=" * 70)

        total = 0
        for name, duration in self.timings.items():
            print(f"  {name}: {duration:.4f}s")
            if not name.startswith("  "):  # Only accumulate top-level timings
                total += duration

        print("-" * 70)
        print(f"  TOTAL: {total:.4f}s")
        print("=" * 70)


timing_stats = TimingStats()


def main(args):
    pipeline_total_start = time.time()

    print("=" * 60)
    print("SAM 3D Body Demo - 3D Mesh Export")
    print("=" * 60)
    print(f"Image: {args.video_path}")
    print(f"Model: {args.model}")
    print(f"Detector: {args.detector}" + (f" ({args.detector_model})" if args.detector in ["yolo", "yolo_pose"] else ""))
    print(f"Hand Box Source: {args.hand_box_source}")
    print(f"Local Checkpoint: {'✓ (' + args.local_checkpoint + ')' if args.local_checkpoint else '✗ (using HuggingFace)'}")

    # ============================================================
    # 1. Load model
    # ============================================================
    print("\n" + "-" * 60)
    print("[1/5] Loading SAM 3D Body model...")
    print("-" * 60)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    model_load_start = time.time()

    t0 = time.time()
    estimator = setup_sam_3d_body(
        hf_repo_id=args.model,
        detector_name=args.detector,
        detector_model=args.detector_model,
        local_checkpoint_path=args.local_checkpoint,  # Local checkpoint
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  [model_loading] setup_sam_3d_body: {time.time() - t0:.4f}s")
    timing_stats.add("  [model_loading] setup_sam_3d_body", time.time() - t0)

    t0 = time.time()
    visualizer = setup_visualizer()
    print(f"  [model_loading] setup_visualizer: {time.time() - t0:.4f}s")
    timing_stats.add("  [model_loading] setup_visualizer", time.time() - t0)

    model_load_total = time.time() - model_load_start
    print(f"  [model_loading] TOTAL: {model_load_total:.4f}s")
    timing_stats.add("[model_loading] TOTAL", model_load_total)
    print("Model loading complete!")

    # ============================================================
    # 2. Read and process image
    # ============================================================
    print("\n" + "-" * 60)
    print(f"[2/5] Processing image: {args.video_path}")
    print("-" * 60)

    if not os.path.exists(args.video_path):
        print(f"Error: Video not found - {args.video_path}")
        return

    print("Loading MHR to SMPL conversion tools")
    smpl_model_path = args.smpl_model_path
    multiview_model_dir = args.nn_model_dir
    mhr2smpl_mapping_path=args.mhr2smpl_mapping_path
    mhr_mesh_path=args.mhr_mesh_path
    smoother_dir=args.smoother_dir
    fusion_runner = MultiViewFusionRunner(
            smpl_model_path=smpl_model_path,
            model_dir=multiview_model_dir,
            mapping_path=mhr2smpl_mapping_path,
            mhr_mesh_path=mhr_mesh_path,
            smoother_dir=smoother_dir,
    )
    smpl_data_list = []
    pose_data_list = []

    # ref (opencv tutorial): https://learnopencv.com/read-write-and-display-a-video-using-opencv-cpp-python/
    cap = cv2.VideoCapture(args.video_path)

    w = int(cap.get(3))
    h = int(cap.get(4))

    # ref (fps): https://learnopencv.com/how-to-find-frame-rate-or-frames-per-second-fps-in-opencv-python-cpp/
    fps = cap.get(cv2.CAP_PROP_FPS)

    os.makedirs(args.output_dir, exist_ok=True)
    # ref: https://github.com/yangtiming/Fast-SAM-3D-Body/blob/main/run_publisher.py
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    handboxes_path = os.path.join(args.output_dir, "hand_boxes.mp4")
    keypoints_path = os.path.join(args.output_dir, "keypoints.mp4")
    meshes_path = os.path.join(args.output_dir, "meshes.mp4")
    sideviews_path = os.path.join(args.output_dir, "sideviews.mp4")
    smpl_out_path = os.path.join(args.output_dir, "smpl_data.npz")
    pose_out_path = os.path.join(args.output_dir, "pose_data.npz")
    video_writer_handboxes =  cv2.VideoWriter(
                            handboxes_path, fourcc, fps, (w, h)
                        )
    video_writer_keypoints =  cv2.VideoWriter(
                            keypoints_path, fourcc, fps, (w, h)
                        )
    video_writer_meshes =  cv2.VideoWriter(
                            meshes_path, fourcc, fps, (w, h)
                        )
    video_writer_sideviews =  cv2.VideoWriter(
                            sideviews_path, fourcc, fps, (w, h)
                        )
    frame_count = 0
    cam_int = None
    pred_cam_t = None
    while(cap.isOpened()):
        print("Processing frame: "+str(frame_count))
        ret,frame = cap.read()
        if ret:
            frame_count = frame_count + 1
            img_cv2 = frame
            img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)

            # Run inference
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            outputs = estimator.process_one_image(
                img_rgb,
                cam_int = cam_int,
                hand_box_source=args.hand_box_source,
            )
            if torch.cuda.is_available():
               torch.cuda.synchronize()
            if not outputs:
               print("No person detected, exiting.")
               return

            for i,person in enumerate(outputs):
                pose_data_list.append(
                        {
                            "pred_keypoints_3d": person["pred_keypoints_3d"]
                        }
                )
                break;
            # ============================================================
            # 2.5. Visualize Hand Boxes
            # ============================================================

            hand_box_img = img_cv2.copy()
            for i, person in enumerate(outputs):
                # Left hand (blue)
                if "lhand_bbox" in person:
                    bbox = person["lhand_bbox"]
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    cv2.rectangle(hand_box_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(hand_box_img, f"L{i}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

                # Right hand (red)
                if "rhand_bbox" in person:
                    bbox = person["rhand_bbox"]
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    cv2.rectangle(hand_box_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(hand_box_img, f"R{i}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
             
                # Save hand box visualization
                video_writer_handboxes.write(hand_box_img)
                

                # Generate concat image: [original, skeleton, mesh, side view]
                concat_img,_ = visualize_sample_together_cam(img_cv2, outputs, estimator.faces)
                print("-------------------------------------------------------------")
                

                # Need to split the concat_img into parts
                h, w = img_cv2.shape[:2]
                video_writer_keypoints.write(concat_img[:, w:2*w].astype(np.uint8))
                video_writer_meshes.write(concat_img[:, 2*w:3*w].astype(np.uint8))
                video_writer_sideviews.write(concat_img[:, 3*w:].astype(np.uint8))

                # SMPL data generation
                #pred_output,pred_verts_canonical,pred_joints,pred_j24 = get_smpl_pose(pred_outputs,converter,smpl_model,device)
                #print("SMPL data generation")
                #print(pred_output.shape)
                #print(pred_verts_canonical.shape)
                #print(pred_joints.shape)
                #print(pred_j24.shape)
                out = outputs[0]
                if(cam_int == None):
                    cam_int = out["pred_cam_int"]
                    pred_cam_t = np.asarray(out["pred_cam_t"], dtype=np.float32)
                pred_vertices = np.asarray(out["pred_vertices"], dtype=np.float32)
                body_quat_xyzw = _compute_body_quat(out["global_rot"])
                smpl_pose, canonical_joints, _betas, _weights = fusion_runner.infer(
                    [(pred_vertices, pred_cam_t)]
                )
                print(pred_cam_t)
                body_quat, smpl_joints, smpl_pose = prepare_publish_pose(
                    body_quat_xyzw, canonical_joints, smpl_pose, cam_int.cpu().numpy()[0]
                )
                #fake_pred_cam_t = (np.max(all_pred_vertices[-2*18439:], axis=0) + np.min(all_pred_vertices[-2*18439:], axis=0)) / 2
                #print()
                smpl_data_list.append(
                        {
                            "body_quat": body_quat,
                            "smpl_joints": smpl_joints,
                            "smpl_pose": smpl_pose,
                            "pred_cam_t": pred_cam_t,
                        }
                )
                

        else:
            break;

    body_quats = np.array([d["body_quat"] for d in smpl_data_list])
    smpl_joints = np.array([d["smpl_joints"] for d in smpl_data_list])
    smpl_poses = np.array([d["smpl_pose"] for d in smpl_data_list])
    pred_cam_ts = np.array([d["pred_cam_t"] for d in smpl_data_list])
    np.savez(
        smpl_out_path,
        body_quats=body_quats,
        smpl_joints=smpl_joints,
        smpl_poses=smpl_poses,
        pred_cam_ts=pred_cam_ts,
    )
    keypoints_3d = np.array([d["pred_keypoints_3d"] for d in pose_data_list])
    np.savez(
        pose_out_path,
        pred_keypoints_3d = keypoints_3d,
    )
    cap.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SAM 3D Body Demo - Export 3D Mesh (PLY) files",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--video_path",
        type=str,
        default='./test.mp4',
        help="Input video path"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Output directory (default: ./output)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="facebook/sam-3d-body-dinov3",
        choices=["facebook/sam-3d-body-dinov3", "facebook/sam-3d-body-vith"],
        help="Model selection (default: facebook/sam-3d-body-dinov3)"
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="yolo",
        choices=["vitdet", "yolo", "yolo_pose"],
        help="Person detector: vitdet (Detectron2), yolo (YOLO11), yolo_pose (YOLO11-Pose with keypoints) (default: yolo)"
    )
    parser.add_argument(
        "--hand_box_source",
        type=str,
        default="body_decoder",
        choices=["body_decoder", "yolo_pose"],
        help="Hand box source: body_decoder (from body decoder output), yolo_pose (computed from YOLO-Pose wrist positions) (default: body_decoder)"
    )
    parser.add_argument(
        "--detector_model",
        type=str,
        default="./checkpoints/yolo/yolo11n.pt",
        help="YOLO model path (default: ./checkpoints/yolo/yolo11n.pt)"
    )
    parser.add_argument(
        "--mask_path",
        type=str,
        default=None,
        help="(Optional) Mask image path for mask-based inference"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="Display visualization results (default: True)"
    )
    parser.add_argument(
        "--no-visualize",
        action="store_false",
        dest="visualize",
        help="Do not display visualization results"
    )
    parser.add_argument(
        "--save_viz",
        action="store_true",
        default=True,
        help="Save visualization images (default: True)"
    )
    parser.add_argument(
        "--local_checkpoint",
        type=str,
        default="./checkpoints/sam-3d-body-dinov3",
        help="Local checkpoint directory path (containing model.ckpt and model_config.yaml), used to override HuggingFace config"
    )
    parser.add_argument(
        "--gt_path",
        type=str,
        default=None,
        help="(Optional) GT SMPL-X parameter file path (.pkl or .npz) for computing MPJPE/PA-MPJPE/PVE"
    )
    parser.add_argument(
        "--smpl-model-path",
        type=str,
        required=True,
        help="SMPL model pickle file",
    )
    parser.add_argument(
        "--nn-model-dir",
        type=str,
        required=True,
        help="NN fusion model directory (contains best_model.pth and sample_idx.npy)",
    )
    parser.add_argument(
        "--mhr2smpl-mapping-path",
        type=str,
        required=True,
        help="Path to mhr2smpl_mapping.npz (mhr_vert_ids or triangle_ids format)",
    )
    parser.add_argument(
        "--mhr-mesh-path",
        type=str,
        default=None,
        help="Path to MHR mesh PLY (required when mapping uses triangle_ids format)",
    )
    parser.add_argument(
        "--smoother-dir",
        type=str,
        default=None,
        help="Smoother checkpoint directory (contains smoother_best.pth and smoother_config.json)",
    )
    parser.add_argument(
        "--mhr_conversion_dir",
        type=str,
        default="./tools/mhr_smpl_conversion",  # NOTE: Configure this path to point to your mhr_smpl_conversion directory
        help="Path to mhr_smpl_conversion tool directory (containing conversion.py, mhr/, etc.)"
    )

    args = parser.parse_args()
    main(args)
