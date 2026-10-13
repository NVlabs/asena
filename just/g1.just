# The G1 MuJoCo model assets (install only, no backend runs here):
# the public GR00T decoupled_wbc g1 assets (g1.xml + meshes + the gait ONNX) and
# MuJoCo Menagerie's unitree_g1 — the model the upper-body validator
# (capra/device/robot_model.py) and the physics twin on the Thor
# (groot-sync-model) need. Both land in backends/g1_mujoco/assets/ (gitignored).

# Fetch GR00T's g1 assets + Menagerie's unitree_g1 into backends/g1_mujoco/assets/ (scripts/install_g1.sh)
install-g1:
    bash scripts/install_g1.sh
