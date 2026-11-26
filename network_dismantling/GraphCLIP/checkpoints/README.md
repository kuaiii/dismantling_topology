# GraphCLIP read-out artifacts (git-ignored)

`dismantle(G, "GraphCLIP")` needs the artifact `graphclip_nd.pt` in this directory.
It is **not** committed: the GPS encoder is 12 layers × 1024 channels (~490 MB), which
does not belong in git.

Build it once:

```bash
python scripts/train_graphclip.py                     # defaults: 12 graphs, 3 epochs
python scripts/train_graphclip.py --pool 24 --epochs 5
```

The artifact contains the graph-encoder weights, the ridge read-out, the training
configuration, the pool identity and a `note` field stating that it is GraphCLIP's
objective retrained on this library's graphs — **not** the authors' released
checkpoint (that one is Google-Drive-only, trained on text-attributed citation
graphs, and has no intervention head). See `docs/LATEST_METHODS_2026.md` §4.

`smoke.pt` (if present) is a throwaway artifact from a 2-graph smoke test; safe to delete.
