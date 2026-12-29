/**
 * Chunked `.npz` Streamer, IndexedDB Cache & `weights_sha256` Verifier (`viewer/npz_streamer.mjs`).
 *
 * - Streams `.npz` checkpoints progressively over HTTP Range / chunked `ReadableStream` fetches
 *   with live byte & tensor progress telemetry.
 * - Verifies deterministic `weights_sha256` matching `bigbabytalk/checkpoint.py:compute_weights_sha256`
 *   (sorted parameter names + `\0` + Python tuple `repr(shape)` + `\0` + IEEE-754 `<f4` bytes),
 *   evicting corrupted browser cache entries automatically on mismatch.
 * - Unpacks `<f2` (FP16), `<f4` (FP32), and `<f8` (FP64) `.npy` members and serializes
 *   trained LoRA or Last-Block adapters back into downloadable `.npz` + `.json` receipts.
 */

const SIG_EOCD = 0x06054b50;
const SIG_ZIP64_LOC = 0x07064b50;
const SIG_ZIP64_EOCD = 0x06064b50;
const SIG_CEN = 0x02014b50;
const SIG_LOC = 0x04034b50;

export const FP16_TO_F32_LUT = (() => {
  const lut = new Float32Array(65536);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    const exp = (h >> 10) & 0x1f;
    const mant = h & 0x03ff;
    if (exp === 0) {
      if (mant === 0) {
        u32[0] = sign;
      } else {
        let m = mant;
        let e = -14;
        while ((m & 0x0400) === 0) {
          m <<= 1;
          e -= 1;
        }
        m &= 0x03ff;
        u32[0] = sign | ((e + 127) << 23) | (m << 13);
      }
    } else if (exp === 31) {
      u32[0] = sign | 0x7f800000 | (mant << 13);
    } else {
      u32[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    lut[h] = f32[0];
  }
  return lut;
})();

export function float16ToFloat32Array(u16) {
  const n = u16.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = FP16_TO_F32_LUT[u16[i]];
  return out;
}

export function float32ToFloat16Uint16Array(f32Arr) {
  const n = f32Arr.length;
  const out = new Uint16Array(n);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  for (let i = 0; i < n; i++) {
    f32[0] = f32Arr[i];
    const x = u32[0];
    const sign = (x >>> 16) & 0x8000;
    let exp = ((x >>> 23) & 0xff) - 127 + 15;
    let mant = (x >>> 13) & 0x03ff;
    if (exp <= 0) {
      if (exp < -10) out[i] = sign;
      else out[i] = sign | ((mant | 0x0400) >>> (1 - exp));
    } else if (exp >= 31) {
      out[i] = sign | 0x7c00;
    } else {
      out[i] = sign | (exp << 10) | mant;
    }
  }
  return out;
}

export function parseNpyBytes(u8, { keepFp16 = false } = {}) {
  if (
    u8.length < 10 ||
    u8[0] !== 0x93 ||
    u8[1] !== 0x4e ||
    u8[2] !== 0x55 ||
    u8[3] !== 0x4d ||
    u8[4] !== 0x50 ||
    u8[5] !== 0x59
  ) {
    throw new Error("Invalid .npy magic header");
  }
  const major = u8[6];
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const hdrLen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  const hdrStart = major === 1 ? 10 : 12;
  const hdrText = new TextDecoder("latin1").decode(u8.subarray(hdrStart, hdrStart + hdrLen));
  const descrM = /'descr'\s*:\s*'([^']+)'/.exec(hdrText);
  const shapeM = /'shape'\s*:\s*\(([^)]*)\)/.exec(hdrText);
  if (!descrM || !shapeM) {
    throw new Error(`Unsupported .npy header: ${hdrText.slice(0, 120)}`);
  }
  const descr = descrM[1];
  const shape = shapeM[1]
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => Number(s));
  const count = shape.length === 0 ? 1 : shape.reduce((a, b) => a * b, 1);
  const rawBytes = u8.subarray(hdrStart + hdrLen);

  let data;
  if (descr === "<f4" || descr === "|f4") {
    const byteLen = count * 4;
    const aligned = new Uint8Array(byteLen);
    aligned.set(rawBytes.subarray(0, byteLen));
    data = new Float32Array(aligned.buffer);
  } else if (descr === "<f2" || descr === "|f2") {
    const byteLen = count * 2;
    const aligned = new Uint8Array(byteLen);
    aligned.set(rawBytes.subarray(0, byteLen));
    const u16 = new Uint16Array(aligned.buffer);
    data = keepFp16 ? u16 : float16ToFloat32Array(u16);
  } else if (descr === "<f8") {
    const byteLen = count * 8;
    const aligned = new Uint8Array(byteLen);
    aligned.set(rawBytes.subarray(0, byteLen));
    const f64 = new Float64Array(aligned.buffer);
    data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = f64[i];
  } else {
    throw new Error(`Unsupported .npy dtype ${descr}`);
  }
  return { shape, descr, data };
}

async function inflateRawBytes(compBytes) {
  if (typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("deflate-raw");
    const writer = ds.writable.getWriter();
    void writer.write(compBytes);
    void writer.close();
    return new Uint8Array(await new Response(ds.readable).arrayBuffer());
  }
  const zlib = await import("node:zlib");
  return new Uint8Array(zlib.inflateRawSync(compBytes));
}

export async function parseNpzBuffer(u8, { keepFp16 = false, onTensor = null } = {}) {
  const bytes = u8 instanceof Uint8Array ? u8 : new Uint8Array(u8);
  const totalSize = bytes.byteLength;
  if (totalSize < 22) throw new Error("Corrupted or truncated .npz archive (< 22 bytes)");

  const tailLen = Math.min(totalSize, 65557 + 128);
  const tail = bytes.subarray(totalSize - tailLen, totalSize);
  const tailDv = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);

  let eocdPos = -1;
  for (let i = tail.length - 22; i >= 0; i--) {
    if (tailDv.getUint32(i, true) === SIG_EOCD) {
      eocdPos = i;
      break;
    }
  }
  if (eocdPos < 0) throw new Error("Corrupted .npz: ZIP End-of-Central-Directory missing");

  let cdEntries = tailDv.getUint16(eocdPos + 10, true);
  let cdSize = tailDv.getUint32(eocdPos + 12, true);
  let cdOffset = tailDv.getUint32(eocdPos + 16, true);

  if (eocdPos >= 20 && tailDv.getUint32(eocdPos - 20, true) === SIG_ZIP64_LOC) {
    const z64Off = Number(tailDv.getBigUint64(eocdPos - 12, true));
    const z64Bytes = bytes.subarray(z64Off, Math.min(totalSize, z64Off + 56));
    const z64Dv = new DataView(z64Bytes.buffer, z64Bytes.byteOffset, z64Bytes.byteLength);
    if (z64Dv.getUint32(0, true) === SIG_ZIP64_EOCD) {
      cdEntries = Number(z64Dv.getBigUint64(32, true));
      cdSize = Number(z64Dv.getBigUint64(40, true));
      cdOffset = Number(z64Dv.getBigUint64(48, true));
    }
  }

  if (cdOffset + cdSize > totalSize) {
    throw new Error("Truncated .npz: Central Directory extends past archive end");
  }

  const cdBytes = bytes.subarray(cdOffset, cdOffset + cdSize);
  const cdDv = new DataView(cdBytes.buffer, cdBytes.byteOffset, cdBytes.byteLength);
  const dec = new TextDecoder("utf-8");

  const entries = [];
  let ptr = 0;
  while (ptr + 46 <= cdBytes.length && entries.length < Math.max(cdEntries, 4096)) {
    if (cdDv.getUint32(ptr, true) !== SIG_CEN) break;
    const method = cdDv.getUint16(ptr + 10, true);
    let compSize = cdDv.getUint32(ptr + 20, true);
    let uncompSize = cdDv.getUint32(ptr + 24, true);
    const nameLen = cdDv.getUint16(ptr + 28, true);
    const extraLen = cdDv.getUint16(ptr + 30, true);
    const commentLen = cdDv.getUint16(ptr + 32, true);
    let locOffset = cdDv.getUint32(ptr + 42, true);
    const name = dec.decode(cdBytes.subarray(ptr + 46, ptr + 46 + nameLen));

    if (compSize === 0xffffffff || uncompSize === 0xffffffff || locOffset === 0xffffffff) {
      let ep = ptr + 46 + nameLen;
      const eEnd = ep + extraLen;
      while (ep + 4 <= eEnd) {
        const hid = cdDv.getUint16(ep, true);
        const hsz = cdDv.getUint16(ep + 2, true);
        if (hid === 0x0001) {
          let zp = ep + 4;
          if (uncompSize === 0xffffffff && zp + 8 <= ep + 4 + hsz) {
            uncompSize = Number(cdDv.getBigUint64(zp, true));
            zp += 8;
          }
          if (compSize === 0xffffffff && zp + 8 <= ep + 4 + hsz) {
            compSize = Number(cdDv.getBigUint64(zp, true));
            zp += 8;
          }
          if (locOffset === 0xffffffff && zp + 8 <= ep + 4 + hsz) {
            locOffset = Number(cdDv.getBigUint64(zp, true));
          }
          break;
        }
        ep += 4 + hsz;
      }
    }
    entries.push({ name, method, compSize, uncompSize, locOffset });
    ptr += 46 + nameLen + extraLen + commentLen;
  }

  const wanted = entries.filter((e) => {
    if (!e.name.endsWith(".npy")) return false;
    const rawKey = e.name.slice(0, -4);
    if (rawKey.startsWith("m::") || rawKey.startsWith("v::") || rawKey.startsWith("opt")) return false;
    const clean = rawKey.startsWith("p::") ? rawKey.slice(3) : rawKey;
    return (
      clean === "embed0.Em" ||
      clean === "posenc0.P" ||
      clean === "out0.Wo" ||
      clean.startsWith("attn") ||
      clean.startsWith("ffn") ||
      clean.startsWith("lora.")
    );
  });

  const tensors = {};
  const shapes = {};
  for (let i = 0; i < wanted.length; i++) {
    const ent = wanted[i];
    const locHdr = bytes.subarray(ent.locOffset, Math.min(totalSize, ent.locOffset + 30));
    const locDv = new DataView(locHdr.buffer, locHdr.byteOffset, locHdr.byteLength);
    if (locDv.getUint32(0, true) !== SIG_LOC) {
      throw new Error(`Corrupt ZIP local header for ${ent.name}`);
    }
    const lNameLen = locDv.getUint16(26, true);
    const lExtraLen = locDv.getUint16(28, true);
    const dataStart = ent.locOffset + 30 + lNameLen + lExtraLen;
    if (dataStart + ent.compSize > totalSize) {
      throw new Error(`Truncated tensor data for ${ent.name}`);
    }
    const rawComp = bytes.subarray(dataStart, dataStart + ent.compSize);
    const npyBytes = ent.method === 0 ? rawComp : await inflateRawBytes(rawComp);
    const rawKey = ent.name.slice(0, -4);
    const cleanKey = rawKey.startsWith("p::") ? rawKey.slice(3) : rawKey;
    const parsed = parseNpyBytes(npyBytes, { keepFp16 });
    tensors[cleanKey] = parsed.data;
    shapes[cleanKey] = parsed.shape;
    if (typeof onTensor === "function") {
      onTensor({ loaded: i + 1, total: wanted.length, name: cleanKey, shape: parsed.shape });
    }
  }
  return { tensors, shapes };
}

function formatPythonTupleShape(shape) {
  if (!shape || shape.length === 0) return "()";
  if (shape.length === 1) return `(${shape[0]},)`;
  return `(${shape.join(", ")})`;
}

/**
 * Pure-JS incremental SHA-256 so arbitrarily large multi-tensor checkpoints hash in O(1) memory
 * identically to `bigbabytalk/checkpoint.py:compute_weights_sha256` without concatenating a single giant buffer.
 */
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export class IncrementalSha256 {
  constructor() {
    this.h = new Uint32Array([
      0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ]);
    this.block = new Uint8Array(64);
    this.blockLen = 0;
    this.totalBytes = 0;
    this.w = new Uint32Array(64);
  }

  _compress(buf, offset) {
    const w = this.w;
    for (let i = 0; i < 16; i++) {
      const j = offset + i * 4;
      w[i] = ((buf[j] << 24) | (buf[j + 1] << 16) | (buf[j + 2] << 8) | buf[j + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const v15 = w[i - 15];
      const s0 = (((v15 >>> 7) | (v15 << 25)) ^ ((v15 >>> 18) | (v15 << 14)) ^ (v15 >>> 3)) >>> 0;
      const v2 = w[i - 2];
      const s1 = (((v2 >>> 17) | (v2 << 15)) ^ ((v2 >>> 19) | (v2 << 13)) ^ (v2 >>> 10)) >>> 0;
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = this.h;
    for (let i = 0; i < 64; i++) {
      const S1 = (((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7))) >>> 0;
      const ch = ((e & f) ^ (~e & g)) >>> 0;
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = (((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10))) >>> 0;
      const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
      const temp2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e;
      e = (d + temp1) >>> 0;
      d = c; c = b; b = a;
      a = (temp1 + temp2) >>> 0;
    }
    this.h[0] = (this.h[0] + a) >>> 0;
    this.h[1] = (this.h[1] + b) >>> 0;
    this.h[2] = (this.h[2] + c) >>> 0;
    this.h[3] = (this.h[3] + d) >>> 0;
    this.h[4] = (this.h[4] + e) >>> 0;
    this.h[5] = (this.h[5] + f) >>> 0;
    this.h[6] = (this.h[6] + g) >>> 0;
    this.h[7] = (this.h[7] + h) >>> 0;
  }

  update(u8) {
    let pos = 0;
    let rem = u8.byteLength;
    this.totalBytes += rem;
    if (this.blockLen > 0) {
      const take = Math.min(64 - this.blockLen, rem);
      this.block.set(u8.subarray(0, take), this.blockLen);
      this.blockLen += take;
      pos += take;
      rem -= take;
      if (this.blockLen === 64) {
        this._compress(this.block, 0);
        this.blockLen = 0;
      }
    }
    while (rem >= 64) {
      this._compress(u8, pos);
      pos += 64;
      rem -= 64;
    }
    if (rem > 0) {
      this.block.set(u8.subarray(pos, pos + rem), 0);
      this.blockLen = rem;
    }
    return this;
  }

  digestHex() {
    const bitLen = BigInt(this.totalBytes) * 8n;
    this.block[this.blockLen++] = 0x80;
    if (this.blockLen > 56) {
      this.block.fill(0, this.blockLen, 64);
      this._compress(this.block, 0);
      this.blockLen = 0;
    }
    this.block.fill(0, this.blockLen, 56);
    const dv = new DataView(this.block.buffer);
    dv.setBigUint64(56, bitLen, false);
    this._compress(this.block, 0);
    return Array.from(this.h, (v) => v.toString(16).padStart(8, "0")).join("");
  }
}

/** Exact port of `bigbabytalk/checkpoint.py:compute_weights_sha256(params)`. */
export function computeWeightsSha256(tensors, shapes) {
  const hasher = new IncrementalSha256();
  const enc = new TextEncoder();
  const names = Object.keys(tensors).sort();
  for (const name of names) {
    const raw = tensors[name];
    const f32 = raw instanceof Uint16Array ? float16ToFloat32Array(raw) : (raw instanceof Float32Array ? raw : Float32Array.from(raw));
    const shapeStr = formatPythonTupleShape(shapes[name]);
    hasher.update(enc.encode(`${name}\0${shapeStr}\0`));
    hasher.update(new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength));
  }
  return hasher.digestHex();
}

// ------------------------- IndexedDB Cache for verified checkpoints -------------------------

const IDB_NAME = "bigbabytalk_ckpt_cache_v1";
const IDB_STORE = "bundles";
const memCache = new Map();

function openCacheDb() {
  if (typeof indexedDB === "undefined" || !indexedDB) return Promise.resolve(null);
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) db.createObjectStore(IDB_STORE);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function getCachedBundle(key) {
  const db = await openCacheDb().catch(() => null);
  if (!db) return memCache.get(key) ?? null;
  return new Promise((resolve) => {
    const tx = db.transaction(IDB_STORE, "readonly");
    const req = tx.objectStore(IDB_STORE).get(key);
    req.onsuccess = () => { db.close(); resolve(req.result ?? null); };
    req.onerror = () => { db.close(); resolve(null); };
  });
}

export async function setCachedBundle(key, bytes) {
  const db = await openCacheDb().catch(() => null);
  if (!db) {
    memCache.set(key, bytes);
    return;
  }
  return new Promise((resolve) => {
    const tx = db.transaction(IDB_STORE, "readwrite");
    tx.objectStore(IDB_STORE).put(bytes, key);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); resolve(); };
  });
}

export async function deleteCachedBundle(key) {
  memCache.delete(key);
  const db = await openCacheDb().catch(() => null);
  if (!db) return;
  return new Promise((resolve) => {
    const tx = db.transaction(IDB_STORE, "readwrite");
    tx.objectStore(IDB_STORE).delete(key);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); resolve(); };
  });
}

/**
 * Stream a `.npz` bundle over HTTP Range / chunked ReadableStream with live progress & SHA-256 verification.
 */
export async function streamVerifiedCheckpoint(url, {
  cacheKey = url,
  expectedWeightsSha256 = null,
  expectedBytes = 0,
  keepFp16 = false,
  signal = null,
  onProgress = null,
  fetchFn = globalThis.fetch,
} = {}) {
  let rawBytes = await getCachedBundle(cacheKey);
  let fromCache = Boolean(rawBytes);

  if (!rawBytes) {
    const res = await fetchFn(url, { mode: "cors", credentials: "omit", signal });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} streaming checkpoint ${url}`);
    }
    const total = Number(res.headers.get("content-length") || expectedBytes || 0);
    if (res.body && typeof res.body.getReader === "function") {
      const reader = res.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        if (typeof onProgress === "function") {
          onProgress({ phase: "download", receivedBytes: received, totalBytes: total, fromCache: false });
        }
      }
      rawBytes = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        rawBytes.set(c, off);
        off += c.byteLength;
      }
    } else {
      rawBytes = new Uint8Array(await res.arrayBuffer());
      if (typeof onProgress === "function") {
        onProgress({ phase: "download", receivedBytes: rawBytes.byteLength, totalBytes: rawBytes.byteLength, fromCache: false });
      }
    }
  } else if (typeof onProgress === "function") {
    onProgress({ phase: "cache-hit", receivedBytes: rawBytes.byteLength, totalBytes: rawBytes.byteLength, fromCache: true });
  }

  let parsed;
  try {
    parsed = await parseNpzBuffer(rawBytes, {
      keepFp16,
      onTensor: (info) => {
        if (typeof onProgress === "function") {
          onProgress({ phase: "unpack", ...info, fromCache });
        }
      },
    });
    const actualSha = computeWeightsSha256(parsed.tensors, parsed.shapes);
    if (expectedWeightsSha256 && actualSha !== expectedWeightsSha256) {
      throw new Error(
        `Checkpoint weights_sha256 mismatch: expected ${expectedWeightsSha256.slice(0, 16)}..., computed ${actualSha.slice(0, 16)}...`
      );
    }
    parsed.weightsSha256 = actualSha;
    parsed.byteLength = rawBytes.byteLength;
    parsed.fromCache = fromCache;
  } catch (err) {
    // Evict corrupted / mismatched browser cache entry per `owl/behaviors/train-and-sample.md`
    await deleteCachedBundle(cacheKey);
    throw err;
  }

  if (!fromCache) {
    await setCachedBundle(cacheKey, rawBytes);
  }
  return parsed;
}

// ------------------------- Export `.npz` writer for trained adapters -------------------------

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(u8) {
  let c = 0xffffffff;
  for (let i = 0; i < u8.length; i++) c = CRC_TABLE[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function encodeNpyFloat32(data, shape) {
  const shStr = formatPythonTupleShape(shape);
  let hdr = `{'descr': '<f4', 'fortran_order': False, 'shape': ${shStr}, }`;
  const baseLen = 10 + hdr.length + 1;
  const pad = (64 - (baseLen % 64)) % 64;
  hdr = hdr + " ".repeat(pad) + "\n";
  const hdrBytes = new TextEncoder().encode(hdr);
  const f32 = data instanceof Float32Array ? data : Float32Array.from(data);
  const out = new Uint8Array(10 + hdrBytes.length + f32.byteLength);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
  new DataView(out.buffer).setUint16(8, hdrBytes.length, true);
  out.set(hdrBytes, 10);
  out.set(new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength), 10 + hdrBytes.length);
  return out;
}

export function exportNpzBytes(tensors, shapes, { prefixP = true } = {}) {
  const keys = Object.keys(tensors).sort();
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const k of keys) {
    const fname = `${prefixP ? "p::" : ""}${k}.npy`;
    const fnameBytes = enc.encode(fname);
    const npy = encodeNpyFloat32(tensors[k], shapes[k]);
    const crc = crc32(npy);

    const loc = new Uint8Array(30 + fnameBytes.length);
    const ldv = new DataView(loc.buffer);
    ldv.setUint32(0, SIG_LOC, true);
    ldv.setUint16(4, 20, true);
    ldv.setUint16(8, 0, true);
    ldv.setUint32(14, crc, true);
    ldv.setUint32(18, npy.byteLength, true);
    ldv.setUint32(22, npy.byteLength, true);
    ldv.setUint16(26, fnameBytes.length, true);
    loc.set(fnameBytes, 30);

    const cen = new Uint8Array(46 + fnameBytes.length);
    const cdv = new DataView(cen.buffer);
    cdv.setUint32(0, SIG_CEN, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint32(16, crc, true);
    cdv.setUint32(20, npy.byteLength, true);
    cdv.setUint32(24, npy.byteLength, true);
    cdv.setUint16(28, fnameBytes.length, true);
    cdv.setUint32(42, offset, true);
    cen.set(fnameBytes, 46);

    localParts.push(loc, npy);
    centralParts.push(cen);
    offset += loc.byteLength + npy.byteLength;
  }

  const cdSize = centralParts.reduce((s, p) => s + p.byteLength, 0);
  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, SIG_EOCD, true);
  edv.setUint16(8, keys.length, true);
  edv.setUint16(10, keys.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, offset, true);

  const out = new Uint8Array(offset + cdSize + 22);
  let pos = 0;
  for (const p of localParts) { out.set(p, pos); pos += p.byteLength; }
  for (const p of centralParts) { out.set(p, pos); pos += p.byteLength; }
  out.set(eocd, pos);
  return out;
}
