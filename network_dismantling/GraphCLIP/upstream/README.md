# Vendored GraphCLIP sources

- **Upstream**: <https://github.com/ZhuYun97/GraphCLIP>
- **Commit**: `ce0ace8bced4d7de5fada250c0402cfa9fa632c2` (main, 2025)
- **Paper**: Zhu et al., *GraphCLIP: Enhancing Transferability in Graph Foundation Models
  for Text-Attributed Graphs*, WWW 2025

## What is vendored

Only the model definition, copied **verbatim** (SHA-256 identical to upstream):

```
models/__init__.py   models/graphclip.py   models/gt.py
models/dp.py         models/encoder.py      models/projector.py
```

That is all the library needs: `graphclip_nx.py` trains GraphCLIP's contrastive
objective with `models.GraphCLIP` and reads node representations from `GPS`
(`models/gt.py`), with the loss helpers in `models/dp.py`.

## What is not vendored

- `data/`, `processed_data/`, `summary/`, `target_data/` — their citation-graph corpus
  (~100 MB) and LLM-written summaries; this library builds its own pairs.
- `checkpoints/` — the authors' checkpoint is Google-Drive-only, has no intervention
  head, and is **not** used here; `python scripts/train_graphclip.py` builds the local
  artifact instead (`network_dismantling/GraphCLIP/checkpoints/graphclip_nd.pt`,
  git-ignored, ~490 MB).
- `train.py`, `eval.py`, `generate_summary.py`, `gen_target_subg.*` — their end-to-end
  pipeline; the library's equivalent lives in `graphclip_nx.py` and
  `scripts/train_graphclip.py`.

## License

The upstream repository ships **no LICENSE file**, so no licence is asserted here.
The files are kept verbatim for research reproducibility; check the upstream
repository before redistributing them.

## Re-fetching and rebuilding

`git` and Python pick up the system proxy on this machine (`http.proxy =
http://127.0.0.1:7897`, visible to `urllib.request.getproxies()`), so both work
directly; the bundled `curl.exe` does **not** use it, which is why `curl` downloads
fail here while `git clone`/`pip`/`huggingface_hub` succeed.

```bash
git clone --depth 1 https://github.com/ZhuYun97/GraphCLIP    # -> commit ce0ace8
diff -r GraphCLIP/models network_dismantling/GraphCLIP/upstream/models   # empty
```

Rebuild the read-out artifact (needs the MiniLM text tower from Hugging Face):

```bash
export HF_ENDPOINT=https://hf-mirror.com          # direct huggingface.co is reset here
python scripts/train_graphclip.py --pool 12 --epochs 3
```

No proxy variable is needed (Python inherits the Windows system proxy); set
`HTTPS_PROXY` only on a machine where the system proxy is not configured.
