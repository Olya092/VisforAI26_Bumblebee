import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

FIG = "scr/phase2_human/figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                     "legend.fontsize": 11, "figure.dpi": 120})

d = np.load("outputs/clip_logits.npz")
m = np.load("outputs/h2_maps.npz")
images = np.load("outputs/cifar100_test_images.npy")
y_all = d["labels"]
names = [str(n).replace("_", " ") for n in d["class_names"]]
sets = [str(s) for s in d["prompt_sets"]]
P = d["logits"][0].astype(np.float32).argmax(-1)
B = sets.index("baseline")
variants = [i for i, s in enumerate(sets) if s not in ("baseline", "baseline_raw")]

ids = m["ids"]
group = m["groups"]
y = y_all[ids]
correct = P[B][ids] == y
nflip = (P[variants][:, ids] != P[B][ids]).sum(0)
animal = group == "animal"
vehicle = group == "vehicle"
stable = animal & (nflip == 0)
unstable = animal & (nflip >= 3)

maps = {"attention rollout": m["rollout"],
        "gradient-weighted attention": m["grad_attention"],
        "saliency (gradient x input)": m["saliency"]}


def border_share(a):
    # share of the map on the outer ring (about 1/7 of the width on each side)
    n = a.shape[-1]
    w = n // 7
    inner = a[:, w:n - w, w:n - w].sum((1, 2)) / a.sum((1, 2))
    even = 1 - ((n - 2 * w) / n) ** 2
    return 1 - inner, even


def focus(a):
    # share of the map in its strongest 10% of cells (10% = completely flat map)
    flat = a.reshape(len(a), -1)
    k = int(np.ceil(0.1 * flat.shape[1]))
    top = np.sort(flat, axis=1)[:, -k:].sum(1) / flat.sum(1)
    return top, k / flat.shape[1]


border = {k: border_share(v) for k, v in maps.items()}
foc = {k: focus(v) for k, v in maps.items()}


def perm_test(a, b, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    obs = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(n):
        rng.shuffle(pooled)
        if abs(pooled[:len(a)].mean() - pooled[len(a):].mean()) >= abs(obs):
            count += 1
    return obs, (count + 1) / (n + 1)


def rank_corr(a, b):
    return np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]


for k in maps:
    b, b_even = border[k]
    f, f_even = foc[k]
    print(f"== {k} ==")
    print(f"  border share (flat map = {b_even:.3f}):")
    for name, sel in [("animal correct", animal & correct), ("animal wrong", animal & ~correct),
                      ("vehicle correct", vehicle & correct), ("vehicle wrong", vehicle & ~correct)]:
        print(f"    {name:16s} n={sel.sum():3d}  {b[sel].mean():.3f}")
    print("    animal - vehicle: %+.3f (p = %.4f)" % perm_test(b[animal], b[vehicle]))
    print("    animal wrong - animal correct: %+.3f (p = %.4f)" % perm_test(b[animal & ~correct], b[animal & correct]))
    print(f"  focus, share in top 10% (flat map = {f_even:.3f}):")
    for name, sel in [("vehicles", vehicle), ("animals stable", stable), ("animals unstable", unstable)]:
        print(f"    {name:16s} n={sel.sum():3d}  {f[sel].mean():.3f}")
    print("    animal - vehicle: %+.3f (p = %.4f)" % perm_test(f[animal], f[vehicle]))
    print("    unstable - stable animals: %+.3f (p = %.4f)" % perm_test(f[unstable], f[stable]))
keys = list(maps)
print("\nagreement between methods (rank correlation of border share / focus):")
for i in range(3):
    for j in range(i + 1, 3):
        print(f"  {keys[i]} vs {keys[j]}: {rank_corr(border[keys[i]][0], border[keys[j]][0]):.2f} / "
              f"{rank_corr(foc[keys[i]][0], foc[keys[j]][0]):.2f}")

# ---- figure 1: average maps
fig, axes = plt.subplots(3, 3, figsize=(11, 11))
for r, (k, v) in enumerate(maps.items()):
    mean_a, mean_v = v[animal].mean(0), v[vehicle].mean(0)
    vmax = max(mean_a.max(), mean_v.max())
    for c, (mp, title) in enumerate([(mean_a, "animals"), (mean_v, "vehicles")]):
        im = axes[r, c].imshow(mp, cmap="viridis", vmin=0, vmax=vmax)
        axes[r, c].set_title(f"{k}\n{title}", fontsize=11)
    fig.colorbar(im, ax=axes[r, :2], fraction=0.03)
    diff = mean_a - mean_v
    lim = np.abs(diff).max()
    im = axes[r, 2].imshow(diff, cmap="coolwarm", vmin=-lim, vmax=lim)
    axes[r, 2].set_title("difference\n(animals - vehicles)", fontsize=11)
    fig.colorbar(im, ax=axes[r, 2], fraction=0.046)
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Where CLIP looks, averaged over 450 images per group\n"
             "(red in the right column: animals get more weight there)")
fig.savefig(f"{FIG}/h2_mean_maps.png", bbox_inches="tight")
plt.close(fig)


def boxes(ax, values, sels, labels, colors, hatches, even, ylabel, title):
    bp = ax.boxplot([values[s] * 100 for s in sels], tick_labels=labels, patch_artist=True,
                    showfliers=False, medianprops={"color": "black", "linewidth": 2},
                    widths=0.6)
    for patch, col, h in zip(bp["boxes"], colors, hatches):
        patch.set_facecolor(col)
        patch.set_hatch(h)
        patch.set_edgecolor("black")
    ax.axhline(even * 100, color="gray", ls="--", lw=1.2, label="flat map")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=10)


# ---- figure 2: border share
sels = [animal & correct, animal & ~correct, vehicle & correct, vehicle & ~correct]
labels = [f"animal\ncorrect\n(n={s.sum()})" if i == 0 else f"animal\nwrong\n(n={s.sum()})" if i == 1
          else f"vehicle\ncorrect\n(n={s.sum()})" if i == 2 else f"vehicle\nwrong\n(n={s.sum()})"
          for i, s in enumerate(sels)]
colors = ["#e66101", "#fdb863", "#2166ac", "#92c5de"]
hatches = ["", "//", "", "//"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
for ax, k in zip(axes, maps):
    boxes(ax, border[k][0], sels, labels, colors, hatches, border[k][1],
          "Share on the image border (%)", k)
fig.suptitle("How much of each map falls on the border of the image")
fig.tight_layout()
fig.savefig(f"{FIG}/h2_border_share.png")
plt.close(fig)

# ---- figure 3: focus for vehicles, stable animals, unstable animals
sels = [vehicle, stable, unstable]
labels = [f"vehicles\n(n={vehicle.sum()})", f"animals\nstable\n(n={stable.sum()})",
          f"animals\nunstable\n(n={unstable.sum()})"]
colors = ["#2166ac", "#e66101", "#fdb863"]
hatches = ["", "", "//"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
for ax, k in zip(axes, maps):
    boxes(ax, foc[k][0], sels, labels, colors, hatches, foc[k][1],
          "Share in the strongest 10% of the map (%)", k)
fig.suptitle("How focused each map is (higher = concentrated on a few spots)\n"
             "unstable = prediction changed under 3 or more of the 11 Phase I prompts")
fig.tight_layout()
fig.savefig(f"{FIG}/h2_focus.png")
plt.close(fig)


# ---- figure 4: examples
def overlay(ax, img, mp, title):
    big = np.array(Image.fromarray(img).resize((224, 224), Image.BILINEAR))
    heat = np.array(Image.fromarray((mp / mp.max() * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR))
    ax.imshow(big)
    ax.imshow(heat, cmap="jet", alpha=0.45)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


cases = [("vehicle, correct", vehicle & correct),
         ("animal, correct, stable", stable & correct),
         ("animal, wrong, unstable", unstable & ~correct)]
fig, axes = plt.subplots(len(cases) * 2, 4, figsize=(11, 16))
rng = np.random.default_rng(1)
for c, (label, sel) in enumerate(cases):
    pick = rng.choice(np.flatnonzero(sel), 2, replace=False)
    for r, j in enumerate(pick):
        row = axes[c * 2 + r]
        i = ids[j]
        row[0].imshow(np.array(Image.fromarray(images[i]).resize((224, 224), Image.BILINEAR)))
        row[0].set_title(f"{label}\n{names[y[j]]} -> {names[P[B][i]]}", fontsize=10)
        row[0].set_xticks([])
        row[0].set_yticks([])
        for col, k in enumerate(maps, start=1):
            overlay(row[col], images[i], maps[k][j], k.replace(" (", "\n("))
fig.tight_layout()
fig.savefig(f"{FIG}/h2_examples.png")
plt.close(fig)

print(f"\nfigures saved to {FIG}/")
