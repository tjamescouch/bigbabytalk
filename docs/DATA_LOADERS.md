# Design Note: Key-Based Data Loaders (`samples/` and `~/sel-data`)

Status: design note, 2026-12-21.

## The problem

Today four repositories resolve external data in four different ways:

| repo | what it does today | friction |
|---|---|---|
| `sel` (`sel/data.py`) | hardcoded `CORPORA` URLs cached in `$SEL_CACHE` (`~/.cache/sel`) plus `csv`, `npz`, `text`, `images` path builtins | adding a dataset edits core library code |
| `sellab` (`sellab/_data.py`) | Python callback `REGISTRY` (`:use raytrace`, `:use stories`) returning `dict[str, array]` | opaque to C++ (`sel2metal`) and requires Python glue per recipe |
| `sel2metal` (`src/data_loader.hpp`) | `--data bundle.npz`, `$SEL2METAL_DATA_DIR`, `$SEL_CACHE`, and repo-discovery heuristics | copies multi-hundred-MB streams through `.npz` zip archives unless hand-sliced |
| `bigbabytalk` (`chat.py`, `instruct_corpora.py`) | baked-in downloaders, license tables, BPE trainers, and shard paths under `artifacts/` and `~/.cache/sel` | mixes network fetching and text cleaning into the training runtime |

A `.sel` program itself has none of this complexity. It only has free external symbols (`Str`, `Xte`, `Yte`, `Clen`, `I`, `dx`, `m`) and expects the host to bind each symbol before solving or evaluating.

## Core idea

A data loader should be an **offline key resolver**:

> *"Fetch me key `X` from either bundled `samples/` or the user's `~/sel-data` directory."*

Downloading, scraping, deduplicating, BPE training, and license checks move out of the runtime into standalone preparation scripts (`fetch_*` / `prep_*`) that write ordinary files and a tiny manifest into `~/sel-data/`. At run time, `sel`, `sellab`, `sel2metal`, and `bigbabytalk` never touch the network; they resolve a key along a fixed search path and memory-map or read the file.

### Search order

Given a key like `tinystories.train` (bundle `tinystories`, field `train`) or a bare key `iris`:

1. **Explicit call / CLI override** (`--data Str=/path/to/train.u16.bin` or `--data-dir /scratch/sel-data`)
2. **User data directory**: `$SEL_DATA_DIR` if set, otherwise `~/sel-data`
3. **Provided repo samples**: `<repo>/samples/` (tiny, MIT-clean smoke fixtures committed in git so tests and gallery pastes run offline in `< 1 s`)

First match wins. Putting `~/sel-data` ahead of `samples/` lets a user drop a full dataset under the same bundle name as a tiny bundled sample without editing the `.sel` program.

## Is `(type, path)` enough?

**Almost — and if primitive element dtypes are part of `type`, then `(type, path)` is the entire record for 90% of keys.**

Self-describing files (`npy`, `npz`, `csv`, `text`, `json`, `images`) already carry their own dimensions and element types, so `(type, path)` is literally all they need.

The three places where bare `(type, path)` needs one small extra field are:

1. **Headerless `mmap` binaries (`u8`, `u16`, `i32`, `f32`, `f64`) with 2+ dimensions**:
   - A 1-D token stream (`train.u16.bin`, `124,510,947` tokens) needs **only** `{"type": "u16", "path": "train.u16.bin"}` — length is `file_bytes / 2`, and both Python (`np.memmap`) and C++ (`mmap(2)`) map it in `0 ms` with zero RAM copy.
   - A 2-D or 3-D raw binary tensor (`Xte` of shape `[512, 192]`) has no header, so it either uses `type: "npy"` (which has a 128-byte header and still memory-maps cleanly!) or adds an optional `"shape": [512, 192]` (where at most one dimension may be `-1`).
2. **Scalar constants (`i64`, `f64`)**:
   - Writing an 8-byte file on disk just to bind `V = 1024` or `m = 64` is awkward. Allowing `"value": 1024` in place of `"path"` keeps scalars inline in the manifest.
3. **Multi-array `.npz` archives**:
   - Addressing one member inside an existing `.npz` either uses `path#member` (`"path": "teach.npz#Tp"`) or an optional `"member": "Tp"` field.

Everything else that looks like "extra loader state" (a BPE tokenizer `bpe.json`, a token character-length vector `Clen`, validation windows `Xte`/`Yte`, or `sellab`'s `start x` initializers) does **not** need a new schema concept — each one is just **another sibling key in the same bundle**.

## Concrete manifest shape

A bundle is a folder (`~/sel-data/<bundle>/` or `samples/<bundle>/`) containing a `manifest.json` (or `data.toml`) plus its files, with relative paths resolved against that folder:

```json
{
  "bundle": "tinystories_400mb_v1024",
  "license": "CDLA-Sharing-1.0",
  "source": "roneneldan/TinyStories@f54c09f",
  "keys": {
    "V":          { "type": "i64",   "value": 1024 },
    "Str":        { "type": "u16",   "path": "train.u16.bin",      "sha256": "..." },
    "Schat":      { "type": "u16",   "path": "chat_train.u16.bin", "sha256": "..." },
    "val":        { "type": "u16",   "path": "val.u16.bin" },
    "test":       { "type": "u16",   "path": "test.u16.bin" },
    "Clen":       { "type": "f32",   "path": "clen.f32.bin" },
    "vocab":      { "type": "vocab", "path": "bpe.json" }
  }
}
```

And a single-file key without a manifest can still resolve by convention (`~/sel-data/shakespeare.txt` -> `type="text"`, `~/sel-data/iris.csv` -> `type="csv"`, `~/sel-data/zoo.npz#X` -> `type="npz"`), so casual one-file experiments need zero boilerplate.

### Canonical `type` table

| `type` | backing artifact | returns in Python / C++ | extra fields |
|---|---|---|---|
| `u8`, `u16`, `i32`, `f32`, `f64` | raw little-endian binary (`.bin`) | `np.memmap` / `mmap` tensor view | optional `shape` (defaults to 1-D `[-1]`) |
| `npy` | NumPy `.npy` array | `np.load(..., mmap_mode="r")` / C++ `.npy` header + `mmap` | none (`dtype` and `shape` are in the 128-byte header) |
| `npz` | `.npz` archive (`path#key`) | `TensorData` | `#member` suffix if archive holds >1 array |
| `i64_scalar`, `f64_scalar` (or `value` literal) | inline number in manifest | scalar constant | uses `value` instead of `path` |
| `text` | UTF-8 text file | raw `str` or char `Corpus` | optional `level` (`"char"` or `"word"`) |
| `csv` | CSV file | `[N, C]` `float64` matrix | none |
| `images` | directory (or class subdirs) | `(X, Y)` normalized `[0, 1]` | optional `size`, `mode` (`"gray"` / `"rgb"`) |
| `vocab` | `bpe.json` / token table | `BPETokenizer` / vocab list (host-side decode only) | none |

## Minimal API surface

In Python (`sel.data` / `bigbabytalk`):

```python
from sel.data import fetch_key, load_bundle

stream = fetch_key("tinystories_400mb_v1024.Str")   # np.memmap uint16, zero copy
clen   = fetch_key("tinystories_400mb_v1024.Clen")  # np.memmap float32
bpe    = fetch_key("tinystories_400mb_v1024.vocab") # BPETokenizer

bundle = load_bundle("raytrace")                    # dict of keys for sellab `:use raytrace`
```

In `sel2metal` CLI:

```sh
sel2metal run models/bpe.sel fit tail_loss --bundle tinystories_400mb_v1024
sel2metal run models/bpe.sel fit tail_loss --data-dir ~/sel-data --key Str=tinystories_400mb_v1024.Schat
```

Because `u8` / `u16` / `f32` / `npy` entries map directly via POSIX `mmap(2)`, `sel2metal` can sample minibatches straight out of a `700M`-token file in `~/sel-data/` without packing temporary `.npz` zip files on every chunk.

## What this buys us

1. **Zero dataset redistribution or license taint in code repos**: git only ever tracks `samples/` (tiny synthetic or public-domain smoke tests) and code. Third-party corpora live strictly in `~/sel-data` with their `license` and `sha256` recorded in `manifest.json`.
2. **One format across Python and Metal/C++**: `sellab :use`, `sel`, `sel2metal`, and `bigbabytalk` read the exact same `~/sel-data/<bundle>/manifest.json`.
3. **Prep scripts become disposable**: adding SimpleWiki, OASST2, Common Pile shards, or sensor captures is a standalone script that writes `.bin`/`.npy` + `manifest.json` into `~/sel-data/<name>/`, touching zero lines of trainer or compiler code.

## Migration path

1. Default data root to `$SEL_DATA_DIR` -> `~/sel-data` (keeping `~/.cache/sel` as a legacy read fallback so existing cached files continue to resolve).
2. Add a ~120-line manifest + key resolver (`fetch_key` / `load_bundle`) supporting the table above, plus a tiny committed `samples/tiny_stories/` fixture for offline unit tests.
3. Have `experiments/fetch_*.py` emit `~/sel-data/<bundle>/manifest.json`, and simplify `train_and_chat.py` / `sel2metal` to take `--bundle <name>` (or `--key K=bundle.subkey`).
