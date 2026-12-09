import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 32
PER_ANIMAL_CLASS = 10
PER_VEHICLE_CLASS = 45

ANIMAL_SUPER = ["aquatic_mammals", "fish", "insects", "large_carnivores",
                "large_omnivores_and_herbivores", "medium_mammals",
                "non-insect_invertebrates", "reptiles", "small_mammals"]
VEHICLE_SUPER = ["vehicles_1", "vehicles_2"]
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

d = np.load("outputs/clip_logits.npz")
y = d["labels"]
cy = d["coarse_labels"]
class_names = [str(n).replace("_", " ") for n in d["class_names"]]
coarse_names = [str(n) for n in d["coarse_names"]]
images = np.load("outputs/cifar100_test_images.npy")

rng = np.random.default_rng(0)
ids, groups = [], []
for k in range(100):
    sup = coarse_names[cy[y == k][0]]
    if sup in ANIMAL_SUPER:
        n, g = PER_ANIMAL_CLASS, "animal"
    elif sup in VEHICLE_SUPER:
        n, g = PER_VEHICLE_CLASS, "vehicle"
    else:
        continue
    chosen = rng.choice(np.flatnonzero(y == k), n, replace=False)
    ids += list(chosen)
    groups += [g] * n
ids = np.array(ids)
print(len(ids), "images selected")

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print("device:", device)

model = CLIPModel.from_pretrained(MODEL_NAME, attn_implementation="eager").to(device).eval()
processor = CLIPProcessor.from_pretrained(MODEL_NAME)
scale = model.logit_scale.exp().item()
for p in model.parameters():
    p.requires_grad_(False)
mean, std = CLIP_MEAN.to(device), CLIP_STD.to(device)

with torch.no_grad():
    prompts = ["a photo of a " + n for n in class_names]
    tok = processor(text=prompts, return_tensors="pt", padding=True)
    tok = {k: v.to(device) for k, v in tok.items() if k in ("input_ids", "attention_mask")}
    txt = model.text_projection(model.text_model(**tok).pooler_output)
    txt = F.normalize(txt, dim=-1)


def rollout(attentions):
    result = None
    for a in attentions:
        a = a.mean(1)
        a = 0.5 * a + 0.5 * torch.eye(a.shape[-1], device=a.device)
        a = a / a.sum(-1, keepdim=True)
        result = a if result is None else a @ result
    cls = result[:, 0, 1:]
    return (cls / cls.sum(-1, keepdim=True)).reshape(-1, 7, 7)


def grad_weighted_rollout(attentions):
    # like rollout, but each attention value is weighted by its gradient for the true class,
    # so attention that does not help the prediction (e.g. "parked" in corners) is dropped
    b, _, t, _ = attentions[0].shape
    result = torch.eye(t, device=attentions[0].device).expand(b, t, t).clone()
    for a in attentions:
        cam = (a.grad * a).clamp(min=0).mean(1)
        result = result + cam @ result
    cls = result[:, 0, 1:]
    cls = cls.clamp(min=1e-12)
    return (cls / cls.sum(-1, keepdim=True)).reshape(-1, 7, 7)


roll_maps, gatt_maps, sal_maps = [], [], []
for start in range(0, len(ids), BATCH_SIZE):
    batch_ids = ids[start:start + BATCH_SIZE]
    # the original 32x32 images; resizing to 224 happens inside torch, so the
    # saliency is measured on the real CIFAR pixels and not on the stretched copy
    x = torch.tensor(images[batch_ids], dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255
    x.requires_grad_(True)
    pixels = (F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1) - mean) / std

    out = model.vision_model(pixel_values=pixels, output_attentions=True)
    for a in out.attentions:
        a.retain_grad()
    emb = F.normalize(model.visual_projection(out.pooler_output), dim=-1)
    true_text = txt[torch.tensor(y[batch_ids], device=device)]
    score = scale * (emb * true_text).sum(-1)
    score.sum().backward()

    with torch.no_grad():
        sal = (x.grad * x).abs().sum(1)                     # gradient x input, 32x32
        sal_maps.append((sal / sal.sum((1, 2), keepdim=True)).cpu())
        roll_maps.append(rollout(out.attentions).cpu())
        gatt_maps.append(grad_weighted_rollout(out.attentions).cpu())
    print(start + len(batch_ids), "/", len(ids))

np.savez("outputs/h2_maps.npz",
         ids=ids, groups=np.array(groups),
         rollout=torch.cat(roll_maps).numpy(),
         grad_attention=torch.cat(gatt_maps).numpy(),
         saliency=torch.cat(sal_maps).numpy())
print("saved outputs/h2_maps.npz")
