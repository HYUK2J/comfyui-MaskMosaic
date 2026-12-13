import torch
import torch.nn.functional as F


class MaskMosaic:
    """
    마스크가 적용된 영역에만 모자이크(픽셀화) 효과를 적용하는 간단한 커스텀 노드입니다.
    LoadImage의 IMAGE와 MASK 출력을 그대로 연결해서 사용할 수 있습니다.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "mosaic_size": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 256,
                        "step": 1,
                        "tooltip": "모자이크 블록 크기(픽셀). 숫자가 클수록 모자이크가 강해집니다. (1 = 원본)",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply_mosaic"
    CATEGORY = "My Custom Nodes"
    DESCRIPTION = "마스크 영역에만 모자이크를 적용합니다. mosaic_size가 클수록 모자이크 농도(블록 크기)가 강해집니다."

    def apply_mosaic(self, image: torch.Tensor, mask: torch.Tensor, mosaic_size: int):
        if mosaic_size <= 1:
            return (image,)

        orig_dtype = image.dtype
        device = image.device
        batch_size, height, width, _ = image.shape

        # Normalize mask shape to (B_m, H_m, W_m)
        m = mask.to(device=device, dtype=torch.float32)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        elif m.ndim == 4:
            if m.shape[1] == 1:
                m = m.squeeze(1)
            elif m.shape[-1] == 1:
                m = m.squeeze(-1)
            else:
                m = m[:, 0, :, :]

        # Align batch size with image
        if m.shape[0] == 1 and batch_size > 1:
            m = m.expand(batch_size, -1, -1)
        elif m.shape[0] < batch_size:
            pad_count = batch_size - m.shape[0]
            m = torch.cat([m, m[-1:].expand(pad_count, -1, -1)], dim=0)
        elif m.shape[0] > batch_size:
            m = m[:batch_size]

        # Align spatial size with image (e.g., LoadImage returns 64x64 zeros when no mask is drawn)
        if m.shape[1] != height or m.shape[2] != width:
            m = F.interpolate(
                m.unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

        m = m.clamp(0.0, 1.0).unsqueeze(-1)  # (B, H, W, 1)

        # Build mosaic image via exact block averaging (no edge darkening on partial border blocks)
        img_f = image.to(dtype=torch.float32)
        img_bchw = img_f.permute(0, 3, 1, 2)  # (B, C, H, W)
        kh = min(int(mosaic_size), height)
        kw = min(int(mosaic_size), width)

        pooled = F.avg_pool2d(
            img_bchw,
            kernel_size=(kh, kw),
            stride=(kh, kw),
            ceil_mode=True,
            count_include_pad=False,
        )
        mosaic_bchw = pooled.repeat_interleave(kh, dim=2).repeat_interleave(kw, dim=3)[
            :, :, :height, :width
        ]
        mosaic = mosaic_bchw.permute(0, 2, 3, 1)  # (B, H, W, C)

        # Composite mosaic onto masked area only
        result = (img_f * (1.0 - m) + mosaic * m).clamp(0.0, 1.0).to(dtype=orig_dtype)
        return (result,)


NODE_CLASS_MAPPINGS = {
    "MaskMosaic": MaskMosaic,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskMosaic": "Mask Mosaic",
}
