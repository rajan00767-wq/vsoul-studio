# VSoul Studio Controlled Pilot Launch Script (does not alter frozen code defaults)
$env:VSOUL_PHASE2_PLANNER_ENABLED = "1"
$env:VSOUL_PHASE2B_LIGHTING_ENABLED = "1"
$env:VSOUL_PHASE2C_POSE_ENABLED = "1"
$env:VSOUL_PHASE2D_GAZE_ENABLED = "0"
$env:VSOUL_PHASE2E_RECONSTRUCTION_ENABLED = "0"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:GLOG_minloglevel = "2"
$env:TF_CPP_MIN_LOG_LEVEL = "2"

Write-Host "Starting VSoul Studio Controlled Pilot (Phase 2A/2B/2C enabled, 2D/2E disabled)..."
python main.py
