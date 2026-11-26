# Cache archive

`results_cache/` holds lossless copies of the V1 LLM call caches in `results/cache/`
(`qwen2.5-3b.sqlite`, 271.6 MB; `smollm2-1.7b.sqlite`, 277.2 MB). Each file exceeds GitHub's
100 MB limit, so it is zstd-compressed (level 19) and split into 45 MB parts.

Restore (from the repository root):

```
for f in qwen2.5-3b smollm2-1.7b; do
  cat cache_archive/results_cache/$f.sqlite.zst.part-* | zstd -d -o results/cache/$f.sqlite
done
(cd results/cache && sha256sum -c ../../cache_archive/results_cache/SHA256SUMS)
```
