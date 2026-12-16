import os
import streamlit.components.v1 as components

_component_path = os.path.dirname(__file__)

_camera_component = components.declare_component(
    "stressvision_camera",
    path=_component_path,
)

def camera_component(key="stressvision-camera", overlay_frame=None):
    return _camera_component(
        key=key,
        overlay_frame=overlay_frame,
        default=None,
        height=500,
    )
