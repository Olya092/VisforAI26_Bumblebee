### Interaction 1

Person: Mykhailo Barabash
AI model: Claude Sonnet 5.5
Comment: previous iteration of the notebook was given to the model

#### Prompt

```
I adjusted and reran the notebook.

Visualizations in it are for figuring out which parts of the model are responsible for misclassification, but differences between templates are not in focus.

Suggest visualizations (possibly interactive) that could help understand how specific prompts influence the result. Final embeddings or hidden layers of the model can be used for this purpose.
```

#### Response

```
Your numbers already show why this is worth a closer look. About 23% of images change correctness depending on the template. The class `plain` goes from 0.65 top-1 with "a photo of a {}" to 0.00 with the bare `{}`.

One fact helps decide what to plot. Predictions are `argmax_c (image · text[t, c])`, so anything that is the same for every class in a template cancels out. Write the text embedding as `grand mean + template effect + class effect + interaction`. Only the class effect and the **template × class interaction** can change a prediction. A template that just shifts everything toward "photo-ness" does nothing by itself.

## Using final embeddings only

**1. Prompt-effect decomposition (text side)**
- **Compute:** from `emb_labels (T, C, D)`, get the template effect (mean over classes), the class effect (mean over templates), and the interaction residual `r[t,c]`.
- **Chart 1:** a stacked bar showing the share of variance from class, template and interaction. This tells you how much of a prompt's influence can matter at all.
- **Chart 2:** a template × class heatmap of `‖r[t,c]‖`, sorted by class, with a click selecting a class. Large cells are the prompt/class pairs where the template changes the meaning of the label (likely `plain`, `ray`, `mouse`).
- **Interactive layer:** a toggle on a 2D PCA of all 500 text embeddings: color by template or class, and optionally subtract the class mean or the template mean.

**2. Template-vs-template margin scatter**
- **Compute:** per image, margin `m_t = sim(true class) − max sim(other class)` under template *t*.
- **Chart:** x = margin under template A, y = margin under B, with two dropdowns to choose A and B and the diagonal drawn. Points in the off-diagonal quadrants flip from correct to wrong or the reverse. It is the same idea as your cell 14, but across templates instead of classes.
- **Interactive layer:** lasso a region, and a linked bar chart shows which classes those images belong to.

**3. Ridgeline of decision scores for a confused pair**
- **Compute:** for a pair such as ray/flatfish, `s_t(i) = sim(i, text[t, A]) − sim(i, text[t, B])`.
- **Chart:** one density row per template, split by true class, with a line at 0. You see how each prompt moves the class distributions relative to the fixed boundary, and the separation between the two class peaks. Add a dropdown for the pair, defaulting to your top confused pairs.

**4. Text-to-image retrieval strip**
- **Compute:** for a chosen class, take each template's text embedding and retrieve the top 8 to 10 images.
- **Chart:** one row per template with the CIFAR thumbnails, using `mark_image` with base64 data URIs, plus precision@k per row. For `plain` you would see directly what the bare word retrieves instead of the intended images. It is easy to read and good for a presentation.

**5. Sensitivity and hubness overview**
- **Chart:** a class × template heatmap of accuracy minus the class's mean over templates, sorted by spread. Next to it, a heatmap of how often each class is predicted per template. Your cell 21 shows flatfish absorbing 266 predictions and ray only 6 in aggregate, and this view shows which templates cause that.
- **Interactive layer:** a click on a class feeds charts 1 to 4.

## Using hidden layers

**6. Text-encoder layer slider**
- **Compute:** run all 500 prompts through `model.text_model(..., output_hidden_states=True)` and take the end-of-text token at each layer.
- **Chart:** a layer slider on a 2D projection colored by template or class, plus a line chart of between-template vs between-class variance by layer.
- **Question answered:** at what depth the template wording stops dominating and the class identity takes over.

**7. Template accuracy across vision layers**
- **Compute:** reuse `layer_cls` and compute zero-shot accuracy per template at each of the 12 layers.
- **Chart:** lines per template over layers. Template differences are probably small early and grow late.
- **Caveat:** this is a logit-lens readout, as with your cell 18, so don't over-interpret early layers.

## Two cheap checks

- **Articles and underscores:** the templates use "a {}" but many classes start with a vowel ("a orchid", "a apple"). I can't see how your embeddings were generated, so check whether `aquarium_fish` or `maple_tree` were embedded with underscores. A grouped bar of accuracy for vowel-initial classes against the rest, per template, would show whether this matters.
- **Does the ensemble add anything?** Your ensemble (0.645 and 0.649) barely beats the best single template (0.642). That suggests the useful part of the templates is shared, which chart 1 can confirm.

## Where I'd start

1. Charts **1**, **3** and **4**, since they use only arrays you already have, make the strongest story, and connect to the ray/flatfish findings.
2. **2** and **5** as the interactive overview.
3. **6** if you want the "which part of the model" angle for templates. It needs the text tower and the tokenizer, but no new data.

Tell me which ones you want and I'll write them as cells that fit your notebook's variables.
```

### Interaction 2

Person: Mykhailo Barabash
AI model: Claude Sonnet 5.5
Comment: chat session was restarted, prompt includes part of the previous response

#### Prompt

```
I have a notebook with visualizations that investigate image classification via CLIP for different text prompts (e.g. "{}", "a photo of {}", "a picture of {}"). The visualizations so far focus more on general behavior, and I want to make a new one to show more clearly differences between prompts.

Implement as a notebook cell the following:

**1. Prompt-effect decomposition (text side)**
- **Compute:** from `emb_labels (T, C, D)`, get the template effect (mean over classes), the class effect (mean over templates), and the interaction residual `r[t,c]`.
- **Chart 1:** a stacked bar showing the share of variance from class, template and interaction. This tells you how much of a prompt's influence can matter at all.
- **Chart 2:** a template × class heatmap of `‖r[t,c]‖`, sorted by class, with a click selecting a class. Large cells are the prompt/class pairs where the template changes the meaning of the label (likely `plain`, `ray`, `mouse`).
- **Interactive layer:** a toggle on a 2D PCA of all 500 text embeddings: color by template or class, and optionally subtract the class mean or the template mean.
```

#### Response

```
Here is the cell. I haven't run it on your real data because only the notebook was uploaded. I tested it on random embeddings of the same shape, and the Altair spec compiled, but I haven't seen the charts rendered. The first run on your data should confirm it.

from sklearn.decomposition import PCA

# ── 1. Decomposition: E[t,c] = mu + a[t] + b[c] + r[t,c] ──────────────────────
E = emb_labels.astype(np.float64)                  # (T, C, D)
T, C, D = E.shape
mu = E.mean(axis=(0, 1))                           # grand mean            (D,)
a = E.mean(axis=1) - mu                            # template effect       (T, D)  mean over classes
b = E.mean(axis=0) - mu                            # class effect          (C, D)  mean over templates
r = E - mu - a[:, None, :] - b[None, :, :]         # interaction residual  (T, C, D)

# sums of squares add up exactly (the three effects are orthogonal)
ss = {"template": C * (a ** 2).sum(), "class": T * (b ** 2).sum(), "interaction": (r ** 2).sum()}
ss_total = ((E - mu) ** 2).sum()
assert np.isclose(sum(ss.values()), ss_total)
share = {k: v / ss_total for k, v in ss.items()}

# ── Chart 1: variance shares (one stacked bar) ───────────────────────────────
parts = ["class", "template", "interaction"]
ends = np.cumsum([share[p] for p in parts])
df_var = pd.DataFrame({
    "component": parts,
    "share": [share[p] for p in parts],
    "start": ends - np.array([share[p] for p in parts]),
    "end": ends,
    "legend": [f"{p}  {share[p]:.1%}" for p in parts],
    "row": "text embeddings",
})
legend_order = list(df_var["legend"])
chart_var = alt.Chart(df_var, title="Where the variance of the text embeddings comes from").mark_bar().encode(
    x=alt.X("start:Q", title="share of total variance", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    x2="end:Q",
    y=alt.Y("row:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
    color=alt.Color("legend:N", sort=legend_order, title=None,
                    scale=alt.Scale(domain=legend_order, range=["#4c78a8", "#f58518", "#e45756"]),
                    legend=alt.Legend(orient="right", labelFontSize=13)),
    tooltip=["component", alt.Tooltip("share:Q", format=".2%")],
).properties(width=900, height=50)

# ── Chart 2: ‖r[t,c]‖ heatmap, click selects a class ─────────────────────────
r_norm = np.linalg.norm(r, axis=-1)                # (T, C)
df_r = pd.DataFrame({
    "template": np.repeat(label_templates, C),
    "class": np.tile(class_names, T),
    "r_norm": r_norm.ravel(),
})
pick = alt.selection_point(name="pick", fields=["class"], on="click", clear="dblclick")

chart_heat = alt.Chart(df_r, title="Interaction ‖r[t,c]‖: where the template changes the meaning of the label (click a class)").mark_rect().encode(
    x=alt.X("class:N", sort=CLASS_ORDER, axis=alt.Axis(labelFontSize=9, labelAngle=-90, title=None)),
    y=alt.Y("template:N", sort=label_templates, title=None),
    color=alt.Color("r_norm:Q", scale=alt.Scale(scheme="inferno"), title="‖r‖"),
    opacity=alt.condition(pick, alt.value(1.0), alt.value(0.3)),
    tooltip=["template", "class", alt.Tooltip("r_norm:Q", format=".3f")],
).add_params(pick).properties(width=900, height=120)

# ── Interactive layer: PCA of all T*C text embeddings ────────────────────────
tpl_idx = np.repeat(np.arange(T), C)
cls_idx = np.tile(np.arange(C), T)
X0 = E.reshape(T * C, D) - mu

frames = []
for sub_c in (False, True):
    for sub_t in (False, True):
        X = X0 - (b[cls_idx] if sub_c else 0) - (a[tpl_idx] if sub_t else 0)
        pca = PCA(n_components=2, random_state=0).fit(X)
        xy = pca.transform(X)
        frames.append(pd.DataFrame({
            "sub_class": sub_c, "sub_template": sub_t,
            "x": xy[:, 0], "y": xy[:, 1],
            "template": np.array(label_templates)[tpl_idx],
            "class": np.array(class_names)[cls_idx],
            "class_rank": [CLASS_ORDER.index(class_names[c]) for c in cls_idx],   # colors neighbours alike
            "prompt": [label_templates[t].format(class_names[c]) for t, c in zip(tpl_idx, cls_idx)],
            "explained": f"{pca.explained_variance_ratio_.sum():.1%}",
        }))
df_pca = pd.concat(frames, ignore_index=True)

color_by = alt.param("color_by", value="template", bind=alt.binding_radio(options=["template", "class"], name="Color by: "))
sub_class = alt.param("sub_class", value=False, bind=alt.binding_checkbox(name="Subtract class mean  "))
sub_template = alt.param("sub_template", value=False, bind=alt.binding_checkbox(name="Subtract template mean  "))

mode_filter = "datum.sub_class == sub_class && datum.sub_template == sub_template"
pos = dict(
    x=alt.X("x:Q", title="PC 1"), y=alt.Y("y:Q", title="PC 2"),
    size=alt.condition(pick, alt.value(70), alt.value(25)),
    opacity=alt.condition(pick, alt.value(0.9), alt.value(0.25)),
    tooltip=["prompt", "template", "class", alt.Tooltip("explained:N", title="variance in 2 PCs")],
)
by_template = alt.Chart(df_pca).mark_point(filled=True).encode(
    color=alt.Color("template:N", sort=label_templates, scale=alt.Scale(scheme="set1"), title="template"), **pos
).transform_filter(f"{mode_filter} && color_by == 'template'")
by_class = alt.Chart(df_pca).mark_point(filled=True).encode(
    color=alt.Color("class_rank:Q", scale=alt.Scale(scheme="sinebow", domain=[0, 99]), legend=None), **pos
).transform_filter(f"{mode_filter} && color_by == 'class'")

chart_pca = (by_template + by_class).add_params(color_by, sub_class, sub_template).properties(
    width=620, height=520,
    title="PCA of all text embeddings (class colors follow CLASS_ORDER; click a class in the heatmap to highlight it)")

(chart_var & chart_heat & chart_pca).resolve_scale(color="independent")

**What it does**

- **Decomposition:** `a` is the template effect (mean over classes), `b` is the class effect (mean over templates), and `r` is the interaction residual. Both effects are centred on the grand mean. The three sums of squares add up exactly to the total, and the cell asserts this, so the shares in Chart 1 sum to 100%.
- **Chart 1:** one stacked bar with the class, template and interaction shares. The percentages are in the legend instead of on the bars, because the template segment is probably too thin to label.
- **Chart 2:** the template × class heatmap of `‖r[t,c]‖`. Clicking a class selects it and double-clicking clears the selection. The selection also highlights that class's five points in the PCA below.
- **PCA:**
  - **Controls:** a radio button chooses coloring by template or class, and two checkboxes subtract the class mean, the template mean, or both. With both ticked, the plot shows exactly the residual `r`.
  - **Computation:** the PCA is refit for each of the four subtraction modes, so every view uses its own best two axes. The tooltip shows how much variance those two components capture.
  - **Class coloring:** it uses a cyclic color scale along `CLASS_ORDER`, so semantically close classes get similar colors. That's more readable than a 100-entry legend.

**Choices to check**

- I read "sorted by class" as `CLASS_ORDER`, to match your other plots. If you'd rather see the biggest interactions first, change the x sort in `chart_heat` to `alt.EncodingSortField("r_norm", op="max", order="descending")`.
- `‖r‖` is in raw embedding units. If your embeddings are unit-normalized, as is typical for CLIP, values read directly as a fraction of the label's length.
- The PCA axes rescale when you toggle subtraction, so don't compare distances across modes by eye. Use the explained-variance figure in the tooltip for that.
```

### Interaction 3

Person: Mykhailo Barabash
AI model: Claude Sonnet 5.5

#### Prompt

```
Here is the resulting plot. Is there anything particularly notable?
```

#### Response

```
Yes, a few things stand out. One caveat on reading the image: I can't make out every label in the heatmap, so for exact pairs use the tooltip or the snippet at the end.

**1. The class dominates, and the template effect doesn't change rankings.**
- Class accounts for 75.7% of the variance, the template 17.9% and the interaction 6.5%.
- The 17.9% is not as large as it looks. A template effect is a constant vector added to every class, so for any image it adds the same amount to all 100 similarities. It leaves the argmax untouched.
- So within a single template, only the class effect and the interaction can change a classification, and the interaction is just 6.5% of the variance. That is the upper bound on how much a prompt can matter in the way you care about.
- The template effect still matters when you mix templates, for example when you average prompts into an ensemble or compare similarity scores across templates.

**2. The PCA shows the template effect as a translation.**
- PC1 is almost purely the template axis. "an illustration depicting a {}" (orange) sits in a separate cluster far to the right.
- The orange cluster has roughly the same vertical spread and shape as the main blob. It looks like the same class structure shifted sideways, which is what an additive model with a small interaction predicts.
- The bare `{}`, "a photo of a {}" and "a picture of a {}" overlap heavily and are close to interchangeable. "an image containing a {}" (purple) sits slightly offset toward the illustration side.

**3. The heatmap's largest interaction is in the bare `{}` row.**
- The brightest cells (up to ‖r‖ ≈ 0.3) are almost all in the bare-name row. That fits the idea that single words are ambiguous without context. The bright cells look like classes such as orange, can, plate and ray, which are words with other meanings.
- The "illustration" row has a mild, fairly uniform purple band across many classes. This template has a style-specific effect on most labels, not a few dramatic ones.
- The three photo-like templates are dark nearly everywhere, so for most classes they are interchangeable.
- Your guesses of `plain`, `ray` and `mouse` aren't obviously the top cells. `ray` looks elevated, but I can't tell from the image whether `plain` or `mouse` stand out.

**4. Reading the interaction share.**
- 6.5% of variance is about 25% in norm terms (√0.065), so the residuals are not negligible.
- With only five templates, one outlier template (here the illustration one) pulls the class means and inflates the residuals of the other rows a little. Part of the bare row's brightness may be that, not only ambiguity.

To check, this lists the top interaction pairs. Computing the interaction without the illustration template would test the outlier effect:

top = np.dstack(np.unravel_index(np.argsort(-r_norm, axis=None)[:15], r_norm.shape))[0]
for t, c in top: print(f"{label_templates[t]!r:32} {class_names[c]:15} {r_norm[t, c]:.3f}")
```


### Interaction 4

Person: Mykhailo Barabash
AI model: Claude Sonnet 5.5
Comment: prompt includes part of an earlier response

#### Prompt

```
As a separate cell implement the following:

**3. Ridgeline of decision scores for a confused pair**
- **Compute:** for a pair such as ray/flatfish, `s_t(i) = sim(i, text[t, A]) − sim(i, text[t, B])`.
- **Chart:** one density row per template, split by true class, with a line at 0. You see how each prompt moves the class distributions relative to the fixed boundary, and the separation between the two class peaks. Add a dropdown for the pair, defaulting to top confused pairs.
```

#### Response

```
Here is the cell. As before, I only tested it on random embeddings of the same shape, where it builds the spec without errors. I haven't seen it rendered or run it on your real data.

import json
from scipy.stats import gaussian_kde

# ── Pairs: top confused pairs (top-1 confusion over all templates), ray/flatfish always included ──
pred_all = image_label_sim.argmax(axis=2)                                   # (image, template)
conf = np.array([np.bincount(pred_all[true_classes == c].ravel(), minlength=len(class_names)) for c in range(len(class_names))], float)
conf /= conf.sum(axis=1, keepdims=True)
sym = np.triu(conf + conf.T, k=1)                                           # unordered pairs, diagonal excluded
N_PAIRS = 10
pairs = [tuple(int(v) for v in np.unravel_index(i, sym.shape)) for i in np.argsort(sym, axis=None)[::-1][:N_PAIRS]]
for extra in [("ray", "flatfish")]:                                         # make sure this pair is selectable
    e = tuple(sorted(class_names.index(c) for c in extra))
    if e not in pairs: pairs.append(e)
pair_label = lambda A, B: f"{class_names[A]} / {class_names[B]}"
pair_labels = [f"{k + 1}. {pair_label(A, B)}" for k, (A, B) in enumerate(pairs)]

# ── Decision scores and densities ────────────────────────────────────────────
# s_t(i) = sim(i, text[t, A]) - sim(i, text[t, B]); > 0 means closer to A (the first class in the label)
T = emb_labels.shape[0]
rows, text_rows = [], []
for label, (A, B) in zip(pair_labels, pairs):
    m = np.isin(true_classes, [A, B])
    S = emb_images[m] @ (emb_labels[:, A] - emb_labels[:, B]).T            # (image in pair, template)
    y_true = true_classes[m]
    lo, hi = S.min(), S.max(); pad = 0.2 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, 150)
    dens = {}
    for t in range(T):
        for c in (A, B):
            dens[t, c] = gaussian_kde(S[y_true == c, t])(grid)
    scale = 1.6 / max(d.max() for d in dens.values())                      # one scale per pair: heights comparable across rows
    for t in range(T):
        base = T - 1 - t                                                   # first template on top
        sa, sb = S[y_true == A, t], S[y_true == B, t]
        sd = np.sqrt((sa.var(ddof=1) + sb.var(ddof=1)) / 2)
        acc = ((sa > 0).sum() + (sb < 0).sum()) / len(S)
        text_rows.append({"pair": label, "template": label_templates[t], "base": base + 0.45, "xr": grid[-1],
                          "info": f"d = {(sa.mean() - sb.mean()) / sd:.2f} · acc {acc:.0%}"})
        for c in (A, B):
            rows.append(pd.DataFrame({"pair": label, "template": label_templates[t], "class": class_names[c],
                                      "x": grid, "density": dens[t, c], "base": base, "top": base + dens[t, c] * scale}))
df_ridge = pd.concat(rows, ignore_index=True)
df_text = pd.DataFrame(text_rows)

# ── Chart ─────────────────────────────────────────────────────────────────────
pair_sel = alt.param("pair_sel", value=pair_labels[0], bind=alt.binding_select(options=pair_labels, name="Pair: "))
row_names = {str(T - 1 - t): label_templates[t] for t in range(T)}            # y axis shows template names
y_axis = alt.Axis(values=list(range(T)), labelExpr=f"{json.dumps(row_names)}[datum.value]",
                  title=None, grid=False, ticks=False, labelFontSize=12)
y_scale = alt.Scale(domain=[-0.05, T - 1 + 1.7])
flt = "datum.pair == pair_sel"

areas = alt.Chart(df_ridge).mark_area(orient="vertical", opacity=0.6, line=True).encode(
    x=alt.X("x:Q", title="decision score  sim(first class) − sim(second class)"),
    y=alt.Y("top:Q", scale=y_scale, axis=y_axis), y2="base:Q",
    color=alt.Color("class:N", title="true class"),
    detail="template:N",
    tooltip=["template", "class"],
).transform_filter(flt)
zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="black", strokeDash=[5, 4], strokeWidth=1.5).encode(x="x:Q")
info = alt.Chart(df_text).mark_text(align="right", baseline="bottom", fontSize=11, color="#444").encode(
    x="xr:Q", y=alt.Y("base:Q", scale=y_scale), text="info:N").transform_filter(flt)

(areas + zero + info).add_params(pair_sel).properties(
    width=800, height=70 * T,
    title="Decision scores for a confused pair: dashed line = boundary (score 0); right: Cohen's d between the class peaks · accuracy")

**How it works**

- **Scores:** for a pair (A, B) it takes the images whose true class is A or B and computes `s_t(i) = sim(i, text[t,A]) − sim(i, text[t,B])` for every template in one matrix product. A positive score means the image is closer to A, which is the first class in the dropdown label.
- **Chart:** each template gets its own density row (the first template is on top), with one colored curve per true class. The dashed line at 0 is the decision boundary. Each row has a right-hand annotation: Cohen's d between the two class means, and accuracy at threshold 0 (images on the correct side).
- **Cohen's d:** it is signed, so a positive d means the peaks sit on the correct sides of 0. A negative d means the template flips the pair. The curves show whether the peaks are well separated, and the accuracy shows whether the boundary sits between them.
- **Dropdown:** it lists the 10 most confused pairs, ranked by symmetric top-1 confusion over all templates. The top pair is selected by default. `ray / flatfish` is appended if it isn't already in the top 10.
- **Row heights:** the density scale is fixed per pair. Heights are comparable across rows within one pair, but not between different pairs.
- **Axis:** the x-axis rescales when you change pairs, because score ranges differ by pair.

**Notes**

- The pair labels are ordered by class index, so for `ray / flatfish` the order depends on how `class_names` sorts them. If you want ray to be the positive side, swap them in the `extra` entry or sort differently.
- With about 100 images per class, the KDE is a smoothed view. A bimodal or heavy-tailed curve is not necessarily a template effect.
- The cell creates about 16k rows of density data and needs the VegaFusion transformer that your imports already enable. Lower `N_PAIRS` or the grid size (150) if it gets slow.
```

### Interaction 
Person: Olha Yehorova 

Most of the interactions were based on providing a short summary of what we already have, my ideas for visualisation and what questions I want to be answered by the vis. After resieving the output it was carefully analyzed and then I asked to correct sertain mistakes which I found. 
I also played with feeding the output of one LLM to another and see what new ideas another tool can give me. 
After I achived some satisfying results my teamate took over, you can see his interactions later above. 
 
