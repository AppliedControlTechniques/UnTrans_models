import mujoco
import numpy as np

MODEL_PATH = "./model/pro_model_after_verification.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

wheel_radius = 0.075

left_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wheel")
right_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wheel")

left_center_z = data.xpos[left_body_id][2]
right_center_z = data.xpos[right_body_id][2]

left_bottom_z = left_center_z - wheel_radius
right_bottom_z = right_center_z - wheel_radius

print("left center z:", left_center_z)
print("left bottom z:", left_bottom_z)

print("right center z:", right_center_z)
print("right bottom z:", right_bottom_z)

print("Left wheel error with reference to floor level:", left_bottom_z)
print("Right wheel error with reference to floor level:", right_bottom_z)