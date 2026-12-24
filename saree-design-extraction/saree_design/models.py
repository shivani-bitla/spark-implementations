"""Optional model steps (need requirements-models.txt; a GPU is recommended).

- tag_images: CLIP zero-shot tags per photo: view (folded, close_up, flat, draped,
  not_saree) and rough attributes (type, fabric, pattern), with scores. Feeds the manifest.
- embed_tiles: DINOv2 embeddings of the repeat-unit tiles, for the motif library
  (clustered in Spark with mining.cluster_embeddings).

Both run locally. No image leaves the machine. Both write chunked Parquet and resume.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from saree_design.parts import done_ids, read_table, write_part

VIEW_PROMPTS = {
    "folded": "a photo of a folded saree showing its border",
    "close_up": "a close-up photo of the woven border of a saree",
    "flat": "a photo of a saree spread out flat",
    "draped": "a photo of a woman wearing a saree",
    "not_saree": "a photo that does not show any saree or fabric",
}

TAG_GROUPS = {
    "saree_type": ["Kanjeevaram", "Banarasi", "Chanderi", "Bandhani", "Patola", "Paithani", "Ikat",
                   "Sambalpuri", "Jamdani", "Tant", "Mysore silk", "printed"],
    "fabric": ["silk", "cotton", "georgette", "chiffon", "organza", "linen", "crepe"],
    "pattern": ["plain", "floral", "zari work", "checks", "stripes", "temple border", "paisley", "embroidered"],
}


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class ClipTagger:
    def __init__(self, model: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k", device: str | None = None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or _device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.model = self.model.to(self.device).eval()
        tokenizer = open_clip.get_tokenizer(model)
        self.groups = {"view": list(VIEW_PROMPTS.values())}
        self.labels = {"view": list(VIEW_PROMPTS)}
        for group, labels in TAG_GROUPS.items():
            self.groups[group] = [f"a photo of a {label} saree" for label in labels]
            self.labels[group] = labels
        with torch.no_grad():
            self.text = {g: self._normalise(self.model.encode_text(tokenizer(p).to(self.device)))
                         for g, p in self.groups.items()}

    def _normalise(self, x):
        return x / x.norm(dim=-1, keepdim=True)

    def tag(self, images) -> list[dict]:
        """images: list of PIL images. Returns one dict per image."""
        torch = self.torch
        batch = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        with torch.no_grad():
            feats = self._normalise(self.model.encode_image(batch))
            rows = [{} for _ in images]
            for group, text in self.text.items():
                probs = (100.0 * feats @ text.T).softmax(dim=-1).cpu().numpy()
                key = "clip_view" if group == "view" else group
                for row, p in zip(rows, probs):
                    row[key] = self.labels[group][int(p.argmax())]
                    row[f"{key}_score"] = float(p.max())
        return rows


def tag_images(features_path: str | Path, input_dir: str | Path, out_dir: str | Path,
               batch_size: int = 32, progress: bool = True) -> int:
    """CLIP tags for every readable image in the features table not yet tagged."""
    from PIL import Image, ImageOps

    feats = read_table(features_path, ["image_id", "path", "error"])
    feats = feats[feats["error"].isna()]
    todo = feats[~feats["image_id"].isin(done_ids(out_dir))]
    tagger = ClipTagger()
    chunk = 20 * batch_size
    for start in range(0, len(todo), chunk):
        part = todo.iloc[start:start + chunk]
        rows = []
        for b in range(0, len(part), batch_size):
            sub = part.iloc[b:b + batch_size]
            images = []
            for p in sub["path"]:
                with Image.open(Path(input_dir) / p) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB"))
            for image_id, tags in zip(sub["image_id"], tagger.tag(images)):
                rows.append({"image_id": image_id, **tags})
        write_part(pd.DataFrame(rows), out_dir)
        if progress:
            print(f"tags: {start + len(part)}/{len(todo)}")
    return len(todo)


def embed_tiles(border_bands_path: str | Path, tiles_dir: str | Path, out_dir: str | Path,
                model: str = "dinov2_vits14", batch_size: int = 64) -> int:
    """DINOv2 embeddings (CLS token) for every repeat-unit tile."""
    import torch
    from PIL import Image
    from torchvision import transforms

    bands = read_table(border_bands_path, ["image_id", "strip_index", "band_index", "tile"]).dropna(subset=["tile"])
    bands = bands[~bands["tile"].isin(done_ids(out_dir, "tile"))]
    device = _device()
    net = torch.hub.load("facebookresearch/dinov2", model).to(device).eval()
    prep = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    rows = []
    for start in range(0, len(bands), batch_size):
        sub = bands.iloc[start:start + batch_size]
        batch = torch.stack([prep(Image.open(Path(tiles_dir) / t).convert("RGB")) for t in sub["tile"]]).to(device)
        with torch.no_grad():
            emb = net(batch).cpu().numpy()
        for rec, vec in zip(sub.itertuples(), emb):
            rows.append({"image_id": rec.image_id, "strip_index": rec.strip_index, "band_index": rec.band_index,
                         "tile": rec.tile, "embedding": vec.astype("float32").tolist()})
    if rows:
        write_part(pd.DataFrame(rows), out_dir)
    return len(rows)
