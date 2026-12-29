/**
 * Byte-level BPE & Raw Uint8 Character Tokenizer (`viewer/bpe.mjs`).
 *
 * Bit-exact JavaScript port of `bigbabytalk/bpe.py`:
 *   1. Complete 256-byte base alphabet (`0..255`) + learned `merges` (`[left, right, new_id]`),
 *      guaranteeing lossless UTF-8 round-trip (`decode(encode(s)) === s`) with zero `<unk>`.
 *   2. Exact GPT-2-style pre-tokenization partition (`PRETOKEN_RE`) preserving every space & newline.
 *   3. Exact `tokenCharLengths` (`Clen[V]`) vector matching `BPETokenizer.__post_init__` in Python
 *      so subword cross-entropy converts directly into character-normalized `nats/char`.
 *   4. Raw `uint8` character vocabulary mode (`CharTokenizer`) for `char.sel` / `taught.sel`.
 */

export const PRETOKEN_RE = /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;

export function pretokenize(text) {
  if (!text) return [];
  return String(text).match(PRETOKEN_RE) || [];
}

function mergePairInSeq(seq, a, b, newId) {
  const out = [];
  const n = seq.length;
  let i = 0;
  while (i < n) {
    if (i + 1 < n && seq[i] === a && seq[i + 1] === b) {
      out.push(newId);
      i += 2;
    } else {
      out.push(seq[i]);
      i += 1;
    }
  }
  return out;
}

/** Count Unicode code points (matching Python `len(str)` on decoded UTF-8). */
export function countCodePoints(str) {
  let count = 0;
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff && i + 1 < str.length) {
      const next = str.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        i += 1;
      }
    }
    count += 1;
  }
  return count;
}

export class BPETokenizer {
  constructor(spec) {
    const merges = Array.isArray(spec?.merges) ? spec.merges : [];
    const expectedV = spec?.vocab_size !== undefined ? Number(spec.vocab_size) : (256 + merges.length);
    if (!(expectedV >= 256 && expectedV <= 65535)) {
      throw new Error(`uint16 byte-level BPE expects vocab_size in [256, 65535]; got ${expectedV}`);
    }
    this.kind = "bpe";
    this.merges = merges;
    this.tokenBytes = new Array(256);
    for (let b = 0; b < 256; b++) {
      this.tokenBytes[b] = new Uint8Array([b]);
    }
    this._mergeRanks = new Map();
    for (let rank = 0; rank < merges.length; rank++) {
      const [aRaw, bRaw, nidRaw] = merges[rank];
      const a = aRaw | 0;
      const b = bRaw | 0;
      const nid = nidRaw !== undefined ? (nidRaw | 0) : this.tokenBytes.length;
      if (nid !== this.tokenBytes.length) {
        throw new Error(`Expected contiguous merge id ${this.tokenBytes.length}, got ${nid}`);
      }
      const la = this.tokenBytes[a];
      const rb = this.tokenBytes[b];
      const joined = new Uint8Array(la.length + rb.length);
      joined.set(la, 0);
      joined.set(rb, la.length);
      this.tokenBytes.push(joined);
      this._mergeRanks.set(a * 65536 + b, { rank, id: nid });
    }
    this.vocabSize = this.tokenBytes.length;
    this._utf8Enc = new TextEncoder();
    this._utf8Dec = new TextDecoder("utf-8", { fatal: false });

    // Exact Clen[V] matching bigbabytalk/bpe.py lines 79-85:
    // idx < 256 -> 1.0; idx >= 256 -> len(tb.decode("utf-8", errors="replace")) in Unicode code points.
    this.tokenCharLengths = new Float64Array(this.vocabSize);
    this.tokenStrings = new Array(this.vocabSize);
    for (let idx = 0; idx < this.vocabSize; idx++) {
      const tb = this.tokenBytes[idx];
      const dec = this._utf8Dec.decode(tb);
      this.tokenStrings[idx] = dec;
      this.tokenCharLengths[idx] = idx < 256 ? 1.0 : countCodePoints(dec);
    }
    this._wordCache = new Map();
  }

  static fromJSON(payload) {
    return new BPETokenizer(typeof payload === "string" ? JSON.parse(payload) : payload);
  }

  _encodePiece(piece) {
    const cached = this._wordCache.get(piece);
    if (cached !== undefined) return cached;
    let ids = Array.from(this._utf8Enc.encode(piece));
    const ranks = this._mergeRanks;
    while (ids.length >= 2) {
      let bestRank = 1_000_000_000;
      let bestA = -1;
      let bestB = -1;
      let bestId = -1;
      for (let k = 0; k < ids.length - 1; k++) {
        const info = ranks.get(ids[k] * 65536 + ids[k + 1]);
        if (info !== undefined && info.rank < bestRank) {
          bestRank = info.rank;
          bestA = ids[k];
          bestB = ids[k + 1];
          bestId = info.id;
        }
      }
      if (bestId < 0) break;
      ids = mergePairInSeq(ids, bestA, bestB, bestId);
    }
    const res = Int32Array.from(ids);
    if (this._wordCache.size < 250_000) {
      this._wordCache.set(piece, res);
    }
    return res;
  }

  /** Encode UTF-8 string into Int32Array of token IDs identical to `bigbabytalk/bpe.py`. */
  encode(text) {
    const str = String(text ?? "");
    if (!str) return new Int32Array(0);
    const pieces = pretokenize(str);
    const out = [];
    for (let p = 0; p < pieces.length; p++) {
      const sub = this._encodePiece(pieces[p]);
      for (let i = 0; i < sub.length; i++) out.push(sub[i]);
    }
    return Int32Array.from(out);
  }

  /** Decode iterable / TypedArray of token IDs back into UTF-8 text. */
  decode(ids) {
    if (!ids || !ids.length) return "";
    let totalBytes = 0;
    const chunks = [];
    for (let i = 0; i < ids.length; i++) {
      const tid = ids[i] | 0;
      if (tid >= 0 && tid < this.vocabSize) {
        const tb = this.tokenBytes[tid];
        chunks.push(tb);
        totalBytes += tb.length;
      }
    }
    const buf = new Uint8Array(totalBytes);
    let off = 0;
    for (let i = 0; i < chunks.length; i++) {
      buf.set(chunks[i], off);
      off += chunks[i].length;
    }
    return this._utf8Dec.decode(buf);
  }

  /** Human-readable label for a single token ID (for attention matrix axes & probability bars). */
  tokenLabel(tid) {
    const id = tid | 0;
    if (id < 0 || id >= this.vocabSize) return `?${id}`;
    const tb = this.tokenBytes[id];
    const s = this._utf8Dec.decode(tb);
    if (s.includes("\ufffd") && tb.length === 1) {
      return `0x${tb[0].toString(16).padStart(2, "0")}`;
    }
    return s
      .replace(/\n/g, "↵")
      .replace(/\t/g, "⇥")
      .replace(/ /g, "·");
  }
}

/** Raw uint8 / character-table tokenizer mode for `char.sel` and `taught.sel`. */
export class CharTokenizer {
  constructor(chars = null) {
    this.kind = "char";
    this._utf8Enc = new TextEncoder();
    this._utf8Dec = new TextDecoder("utf-8", { fatal: false });
    if (Array.isArray(chars) && chars.length > 0) {
      this.chars = chars.slice();
      this.vocabSize = this.chars.length;
      this._c2i = new Map();
      for (let i = 0; i < this.vocabSize; i++) this._c2i.set(this.chars[i], i);
      this.byteMode = false;
    } else {
      this.chars = null;
      this.vocabSize = 256;
      this._c2i = null;
      this.byteMode = true;
    }
    this.tokenCharLengths = new Float64Array(this.vocabSize);
    this.tokenCharLengths.fill(1.0);
  }

  encode(text) {
    const str = String(text ?? "");
    if (!str) return new Int32Array(0);
    if (this.byteMode) {
      return Int32Array.from(this._utf8Enc.encode(str));
    }
    const fallback = this._c2i.get(" ") ?? 0;
    const out = [];
    for (const ch of str) {
      out.push(this._c2i.get(ch) ?? fallback);
    }
    return Int32Array.from(out);
  }

  decode(ids) {
    if (!ids || !ids.length) return "";
    if (this.byteMode) {
      const u8 = new Uint8Array(ids.length);
      for (let i = 0; i < ids.length; i++) u8[i] = ids[i] & 0xff;
      return this._utf8Dec.decode(u8);
    }
    let s = "";
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i] | 0;
      if (id >= 0 && id < this.vocabSize) s += this.chars[id];
    }
    return s;
  }

  tokenLabel(tid) {
    const s = this.decode([tid]);
    return s.replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/ /g, "·") || `0x${(tid & 0xff).toString(16)}`;
  }
}
