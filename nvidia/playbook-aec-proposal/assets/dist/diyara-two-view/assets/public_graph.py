"""Build the public two-camera image-edit graph from the current Blender passes."""


def recipe(view, warm=False):
    if view not in ("hero", "ext_se"):
        raise ValueError("Unknown camera: " + view)
    graph = {}

    def node(key, kind, title, **inputs):
        graph[str(key)] = {"class_type": kind, "inputs": inputs, "_meta": {"title": title}}
        return [str(key), 0]

    width, height = (256, 256) if warm else (896, 1120)
    if warm:
        guide = depth = node(1, "EmptyImage", "Model warm-up", width=width, height=height,
                             batch_size=1, color=0x808080)
        references = {"image1": guide}
    else:
        def load(key, title, path, method, crop="disabled"):
            image = node(key, "LoadImage", title, image=path)
            return node(key + 10, "ImageScale", title + " at issue size", image=image,
                        upscale_method=method, width=width, height=height, crop=crop)

        def composite(key, title, destination, source, mask):
            return node(key, "ImageCompositeMasked", title, x=0, y=0, resize_source=False,
                        destination=destination, source=source, mask=mask)

        role = "Hero" if view == "hero" else "Southeast street level"
        prefix = f"ub02_00_{view}_"
        beauty = load(1, role + " | Blender beauty", prefix + "beauty_00.png", "lanczos")
        camera_depth = load(2, role + " | Blender depth", prefix + "depth_00.png", "bilinear")
        matte_image = load(30, role + " | Building silhouette", prefix + "mask_00.png", "bilinear")
        plate = load(31, role + " | Clean city plate", f"visual/plates/{view}.jpg", "lanczos", crop="center")
        matte = node(32, "ImageToMask", "White selects the current building", image=matte_image, channel="red")
        guide = composite(33, "Place the current building on its city plate", plate, beauty, matte)
        black = node(34, "EmptyImage", "Far background depth", width=width, height=height,
                     batch_size=1, color=0)
        depth = composite(35, "Registered building depth", black, camera_depth, matte)
        references = {"image1": guide, "image2": plate, "image3": beauty}

    model = node(3, "UNETLoader", "Image edit model",
                 unet_name="qwen_image_edit_2511_bf16.safetensors", weight_dtype="default")
    clip = node(4, "CLIPLoader", "Visual text encoder", clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors",
                type="qwen_image", device="default")
    vae = node(5, "VAELoader", "Image VAE", vae_name="qwen_image_vae.safetensors")
    patch = node(6, "ModelPatchLoader", "Depth conditioning", name="qwen_image_depth_diffsynth_controlnet.safetensors")
    model = node(8, "ModelSamplingAuraFlow", "Flow sampling", model=model, shift=3.1)
    model = node(18, "CFGNorm", "Normalize guidance", model=model, strength=1.0, pre_cfg=False)
    model = node(7, "QwenImageDiffsynthControlnet", "Constrain to the current tower depths",
                 model=model, model_patch=patch, vae=vae, image=depth, strength=1.5)

    finish = ("Catch the sky and neighbouring roofs in successive facets of the glass."
              if view == "hero" else
              "Give the podium glazing street-level reflections, subtle interior light and legible entrances.")
    prompt = ("Finish the two buildings in image 1 as an architectural photograph. Match the sun angle, "
              "exposure, atmospheric perspective and reflected colours of the actual street in image 2. "
              "Image 3 fixes the unequal roof heights, podium, curved ivory bands, terraces and slab spacing. "
              "Retain their silhouette and the camera composition. " + finish)
    pos = node(20, "TextEncodeQwenImageEditPlus", "Photographic facade and light", clip=clip, vae=vae,
               prompt="Architectural materials" if warm else prompt, **references)
    neg = node(21, "TextEncodeQwenImageEditPlus", "Avoid invented geometry", clip=clip, vae=vae,
               prompt="extra towers, altered crowns, shifted camera, repeated floors, illustration, flat reflections",
               **references)
    latent = node(22, "VAEEncode", "Encode the registered composition", pixels=guide, vae=vae)
    if not warm:
        latent = node(36, "SetLatentNoiseMask", "Restrict material edits to the building",
                      samples=latent, mask=matte)
    sample = node(23, "KSampler", "Finish glass, stone and lighting", model=model, positive=pos, negative=neg,
                  latent_image=latent, seed=56043 if view == "hero" else 43056, steps=1 if warm else 40,
                  cfg=4.0, sampler_name="euler", scheduler="simple", denoise=1.0 if warm else 0.64)
    result = node(24, "VAEDecode", "Photographic building finish", samples=sample, vae=vae)
    if warm:
        node(9, "PreviewImage", "Warm-up preview", images=result)
    else:
        inset = node(37, "GrowMask", "Keep the native silhouette edge", mask=matte, expand=-1,
                     tapered_corners=True)
        result = composite(38, "Finish the facade inside the native silhouette", guide, result, inset)
        node(9, "SaveImage", role + " final PNG", images=result, filename_prefix="diyara/" + view)
    return graph
