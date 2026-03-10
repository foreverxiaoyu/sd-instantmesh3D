import gradio as gr
import fnmatch
import json
import time
import sys
import os
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import modules.scripts as scripts
from modules import script_callbacks
from modules import shared
from modules import extensions

from src.utils.train_util import instantiate_from_config
from src.utils.camera_util import (
    FOV_to_intrinsics,
    get_zero123plus_input_cameras,
    get_circular_camera_poses,
)
from src.utils.mesh_util import save_obj
from src.utils.infer_util import remove_background, resize_foreground
from src.utils.camera_util import (
    get_circular_camera_poses,
    FOV_to_intrinsics,
)
from src.utils.infer_util import remove_background, resize_foreground
from src.utils.mesh_util import save_obj
from src.utils.camera_util import get_zero123plus_input_cameras


class Script(scripts.Script):
    def __init__(self) -> None:
        super().__init__()

    def title(self):
        return "InstantMesh"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        return ()


def get_self_extension():
    if '__file__' in globals():
        filepath = __file__
    else:
        import inspect
        filepath = inspect.getfile(lambda: None)
    for ext in extensions.active():
        if ext.path in filepath:
            return ext


def on_ui_settings():
    section = ('instantmesh', "InstantMesh")
    shared.opts.add_option("instantmesh_output_format", shared.OptionInfo(
        "obj", "Output format", gr.Radio, {"choices": ['obj']}, section=section))
    shared.opts.add_option("instantmesh_output_prefix", shared.OptionInfo(
        "mesh", "Output Prefix", None, section=section))


# Global variables for models (loaded lazily)
pipeline = None
model = None
device = None
IS_FLEXICUBES = False
infer_config = None


def load_models():
    global pipeline, model, device, IS_FLEXICUBES, infer_config

    if pipeline is not None:
        return

    from omegaconf import OmegaConf
    from pytorch_lightning import seed_everything
    from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
    from huggingface_hub import hf_hub_download
    from torchvision.transforms import v2



    seed_everything(0)

    config_path = 'extensions/sd-instantmesh/configs/instant-mesh-large.yaml'
    config = OmegaConf.load(config_path)
    config_name = os.path.basename(config_path).replace('.yaml', '')
    model_config = config.model_config
    infer_config = config.infer_config

    IS_FLEXICUBES = True if config_name.startswith('instant-mesh') else False

    device = torch.device('cuda')

    print('Loading diffusion model ...')
    pipeline = DiffusionPipeline.from_pretrained(
        "sudo-ai/zero123plus-v1.2",
        custom_pipeline="sudo-ai/zero123plus-pipeline",
        torch_dtype=torch.float16,
    )
    pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipeline.scheduler.config, timestep_spacing='trailing'
    )

    unet_ckpt_path = hf_hub_download(repo_id="TencentARC/InstantMesh", filename="diffusion_pytorch_model.bin", repo_type="model")
    state_dict = torch.load(unet_ckpt_path, map_location='cpu')
    pipeline.unet.load_state_dict(state_dict, strict=True)

    pipeline = pipeline.to(device)

    print('Loading reconstruction model ...')
    model_ckpt_path = hf_hub_download(repo_id="TencentARC/InstantMesh", filename="instant_mesh_large.ckpt", repo_type="model")
    model = instantiate_from_config(model_config)
    state_dict = torch.load(model_ckpt_path, map_location='cpu')['state_dict']
    state_dict = {k[14:]: v for k, v in state_dict.items() if k.startswith('lrm_generator.') and 'source_camera' not in k}
    model.load_state_dict(state_dict, strict=True)

    model = model.to(device)
    if IS_FLEXICUBES:
        model.init_flexicubes_geometry(device, fovy=30.0)
    model = model.eval()

    print('Loading Finished!')


def get_render_cameras(batch_size=1, M=120, radius=2.5, elevation=10.0, is_flexicubes=False):

    c2ws = get_circular_camera_poses(M=M, radius=radius, elevation=elevation)
    if is_flexicubes:
        cameras = torch.linalg.inv(c2ws)
        cameras = cameras.unsqueeze(0).repeat(batch_size, 1, 1, 1)
    else:
        extrinsics = c2ws.flatten(-2)
        intrinsics = FOV_to_intrinsics(30.0).unsqueeze(0).repeat(M, 1, 1).float().flatten(-2)
        cameras = torch.cat([extrinsics, intrinsics], dim=-1)
        cameras = cameras.unsqueeze(0).repeat(batch_size, 1, 1)
    return cameras


def images_to_video_local(images, output_path, fps=30):
    import imageio
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    frames = []
    for i in range(images.shape[0]):
        frame = (images[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8).clip(0, 255)
        frames.append(frame)
    imageio.mimwrite(output_path, np.stack(frames), fps=fps, codec='h264')
    


def check_input_image(input_image):
    if input_image is None:
        raise gr.Error("No image uploaded!")


def preprocess(input_image, do_remove_background):

    import rembg
    rembg_session = rembg.new_session() if do_remove_background else None
    if do_remove_background:
        input_image = remove_background(input_image, rembg_session)
        input_image = resize_foreground(input_image, 0.85)
    return input_image


def generate_mvs(input_image, sample_steps, sample_seed):
    from pytorch_lightning import seed_everything
    from torchvision.transforms import v2
    from einops import rearrange

    load_models()

    seed_everything(sample_seed)

    generator = torch.Generator(device=device)
    z123_image = pipeline(
        input_image,
        num_inference_steps=sample_steps,
        generator=generator,
    ).images[0]

    show_image = np.asarray(z123_image, dtype=np.uint8)
    show_image = torch.from_numpy(show_image)
    show_image = rearrange(show_image, '(n h) (m w) c -> (n m) h w c', n=3, m=2)
    show_image = rearrange(show_image, '(n m) h w c -> (n h) (m w) c', n=2, m=3)
    show_image = Image.fromarray(show_image.numpy())

    return z123_image, show_image


def make_mesh(mesh_fpath, planes):


    load_models()

    mesh_basename = os.path.basename(mesh_fpath).split('.')[0]
    mesh_dirname = os.path.dirname(mesh_fpath)

    with torch.no_grad():
        mesh_out = model.extract_mesh(
            planes,
            use_texture_map=False,
            **infer_config,
        )

        vertices, faces, vertex_colors = mesh_out
        vertices = vertices[:, [1, 2, 0]]
        vertices[:, -1] *= -1
        faces = faces[:, [2, 1, 0]]

        save_obj(vertices, faces, vertex_colors, mesh_fpath)

        print(f"Mesh saved to {mesh_fpath}")

    return mesh_fpath


def make3d(images):
    from torchvision.transforms import v2
    from einops import rearrange


    load_models()

    try:
        output_format = shared.opts.instantmesh_output_format
    except:
        output_format = 'obj'

    try:
        output_prefix = shared.opts.instantmesh_output_prefix
    except:
        output_prefix = 'mesh'

    timestamp = int(time.time())

    images = np.asarray(images, dtype=np.float32) / 255.0
    images = torch.from_numpy(images).permute(2, 0, 1).contiguous().float()
    images = rearrange(images, 'c (n h) (m w) -> (n m) c h w', n=3, m=2)

    input_cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to(device)
    render_cameras = get_render_cameras(
        batch_size=1, radius=4.5, elevation=20.0, is_flexicubes=IS_FLEXICUBES).to(device)

    images = images.unsqueeze(0).to(device)
    images = v2.functional.resize(images, (320, 320), interpolation=3, antialias=True).clamp(0, 1)

    # Get extension path for output directory
    ext = get_self_extension()
    if ext is not None:
        output_dir = os.path.join(ext.path, "outputs")
    else:
        output_dir = os.path.join(os.getcwd(), "extensions/sd-instantmesh/outputs")
    os.makedirs(output_dir, exist_ok=True)
    mesh_fpath = os.path.join(output_dir, f'{output_prefix}_{timestamp}.{output_format}')
    video_fpath = os.path.join(output_dir, f'{output_prefix}_{timestamp}.mp4')

    with torch.no_grad():
        planes = model.forward_planes(images, input_cameras)

        chunk_size = 20 if IS_FLEXICUBES else 1
        render_size = 384

        frames = []
        for i in tqdm(range(0, render_cameras.shape[1], chunk_size)):
            if IS_FLEXICUBES:
                frame = model.forward_geometry(
                    planes,
                    render_cameras[:, i:i+chunk_size],
                    render_size=render_size,
                )['img']
            else:
                frame = model.synthesizer(
                    planes,
                    cameras=render_cameras[:, i:i+chunk_size],
                    render_size=render_size,
                )['images_rgb']
            frames.append(frame)
        frames = torch.cat(frames, dim=1)

        images_to_video_local(
            frames[0],
            video_fpath,
            fps=30,
        )

        print(f"Video saved to {video_fpath}")

    mesh_fpath = make_mesh(mesh_fpath, planes)

    return video_fpath, mesh_fpath


def on_ui_tabs():
    with gr.Blocks(analytics_enabled=False) as instantmesh_ui:
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(
                    label="Input Image",
                    image_mode="RGBA",
                    sources="upload",
                    width=256,
                    height=256,
                    type="pil",
                    elem_id="instantmesh_input_image",
                )
                processed_image = gr.Image(
                    label="Processed Image",
                    image_mode="RGBA",
                    width=256,
                    height=256,
                    type="pil",
                    interactive=False,
                    visible=False
                )
                with gr.Row():
                    do_remove_background = gr.Checkbox(
                        label="Remove Background", value=True
                    )
                    sample_seed = gr.Number(value=42, label="Seed Value", precision=0)

                    sample_steps = gr.Slider(
                        label="Sample Steps",
                        minimum=30,
                        maximum=75,
                        value=75,
                        step=5
                    )

                with gr.Row():
                    submit = gr.Button("Generate", variant="primary")

            with gr.Column():
                with gr.Row():
                    mv_show_images = gr.Image(
                        label="Generated Multi-views",
                        type="pil",
                        width=379,
                        interactive=False
                    )

                    output_video = gr.Video(
                        label="Video",
                        format="mp4",
                        width=379,
                        autoplay=True,
                        interactive=False
                    )

                with gr.Row():
                    output_model = gr.Model3D(
                        label="Output Model",
                        width=768,
                        interactive=False,
                    )

        import_id = 'instantmesh-import'
        id = lambda s: f'instantmesh-{s}'
        js = lambda s: f'globalThis["{id(s)}"]'

        ext = get_self_extension()

        if ext is None:
            return []

        js_ = [f'{x.path}?{os.path.getmtime(x.path)}' for x in ext.list_files('javascript/lazyload', '.js')]
        js_.insert(0, ext.path)
        gr.HTML(value='\n'.join(js_), elem_id=import_id, visible=False)

        mv_images = gr.State()

        submit.click(fn=check_input_image, inputs=[input_image]).success(
            fn=preprocess,
            inputs=[input_image, do_remove_background],
            outputs=[processed_image],
        ).success(
            fn=generate_mvs,
            inputs=[processed_image, sample_steps, sample_seed],
            outputs=[mv_images, mv_show_images],
        ).success(
            fn=make3d,
            inputs=[mv_images],
            outputs=[output_video, output_model]
        )

    return [(instantmesh_ui, "InstantMesh", "instantmesh")]


script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_ui_tabs(on_ui_tabs)
