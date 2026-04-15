# STGCNN-Plus: SOG/COG-aware Three-Point Upgrade

Upgrades over Social-STGCNN:
1) MADGConv (motion-aware dynamic graph conv, SE(2)-equivariant-ish)
2) TemporalHybrid: Dilated-TCN × MambaLite (SSM surrogate) with gated fusion
3) Two-stage decoding: deterministic head + diffusion residual refiner
+ Kinematics consistency losses

Quick start:
    pip install torch
    python -m stgcnn_plus.train

Note: Replace MambaLite with official mamba-ssm if desired.
