---
title: "Sample post"
description: "A template showing text, math, code, images and video."
tags: [template]
math: true
---

<!--
  To publish a post:
  1. Copy this file to _posts/ and name it YYYY-MM-DD-your-title.md
  2. Edit the fields above and the text below, then delete this comment.
  3. Commit and push. Files left in _drafts/ are never published.

  The file name after the date becomes the address: /blog/your-title/
  Keep `math: true` only if the post has equations.
-->

The first paragraph appears as the summary in the post list when there is no `description`. Links look like [this one](https://amirhossein-razlighi.github.io/), and you can use **bold** or *italic* text.

## Math

Inline math such as $$x_t = (1-t)\,\epsilon + t\,x_1$$ stays in the sentence. An equation on its own lines is centred:

$$
\mathcal{L} = \mathbb{E}_{t,\,x_1,\,\epsilon}\,\big\lVert v_\theta(x_t, t) - (x_1 - \epsilon) \big\rVert^2
$$

## Code

```python
import torch

def flow_matching_loss(model, x1):
    eps = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], *[1] * (x1.ndim - 1), device=x1.device)
    xt = (1 - t) * eps + t * x1  # straight path from noise to data
    return ((model(xt, t) - (x1 - eps)) ** 2).mean()
```

## Video and images

Put media files in `images/` and point to them from the root of the site.

<figure>
  <video src="/images/next_best_move.mp4" autoplay muted loop playsinline></video>
  <figcaption>A looping video with a caption.</figcaption>
</figure>

![A still frame from a lip-reading result](/images/read_my_lips.jpg)

## Quotes, tables and footnotes

> A quoted passage or a side remark.

| Column | Another column |
|---|---|
| value | value |

A statement that needs a source.[^1]

[^1]: The footnote text goes here.
