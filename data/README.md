# Data: OPRB (Occluded Pages Restoration Benchmark)

Put the dataset here. **Only the `test` split is used.** Nothing in this folder is committed (see `.gitignore`).

Expected layout. Paths can be changed in `configs/default.yaml` or with `--data_root`.

```
data/OPRB/
└── test/
    ├── text/            # 6,000 images, occlusions on text regions
    │   ├── img/         # occluded input images   (model input)
    │   ├── gt/          # ground-truth token files (evaluation only)
    │   ├── annots/      # (optional) annotations of the occluded page
    │   └── img_gt/      # (optional) clean images, not used
    └── nontext/         # 3,000 images, occlusions on non-text regions
        ├── img/
        ├── gt/
        ├── annots/
        └── img_gt/
```

## Ground-truth format

Each `gt/<name>.txt` file matches `img/<name>.jpg` and has one token per line (DocBank style, tab-separated):

```
token  <coordinates ...>  [extra metadata, e.g. font / layout label]
```

* Column 1 is the token text. The other columns are parsed as numbers where possible.
* DocBank placeholder tokens such as `##LTFigure##` and `##LTLine##` are dropped.
* The reference page text is the tokens joined in file order (`src/dataset.py`).

> **Check this after downloading:** open a few `gt/` files and make sure the parser in
> `src/dataset.py::parse_annotation_file` reads them correctly. Then run
> `python scripts/dataset_stats.py`.

## Occlusion type (for the robustness analysis)

If the occlusion type (stamp, ink, scribble, dust, whitener, ...) is encoded in the file name, set
`data.occlusion_type_regex` in `configs/default.yaml` to a regex with a named group `type`. Example:
`"_(?P<type>stamp|ink|scribble|dust|whitener|correction)"`. Otherwise every sample is tagged `unknown`.
