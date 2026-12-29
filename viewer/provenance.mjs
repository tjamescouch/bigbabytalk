/**
 * Greedy LZ77 Splice Decomposition & Anti-Parrot Verbatim Provenance (`viewer/provenance.mjs`).
 *
 * Exact JavaScript port of `bigbabytalk/provenance.py`:
 *   1. Linear-monotonic two-pointer witness scan (`exactMaxMatches`) computing for every
 *      start offset `i` the exact longest prefix of `text[i:]` occurring verbatim in `corpus`.
 *   2. Per-character maximum covering verbatim span (`< 20c` glue, `20..31c` phrase,
 *      `32..47c` clause, `>= 48c` PLAN.md anti-parrot threshold).
 *   3. Greedy left-to-right maximal verbatim factors (`f_1 | f_2 | ... | f_m`) where every
 *      boundary `|` marks an exact position where zero corpus passages continue.
 */

export function flattenWhitespace(raw) {
  return String(raw ?? "").trim().replace(/\s+/g, " ");
}

export function exactMaxMatches(text, corpus) {
  const n = text.length;
  const cn = corpus.length;
  if (n === 0 || cn === 0) {
    return { maxAt: new Int32Array(n), witnessAt: new Int32Array(n).fill(-1) };
  }
  const maxAt = new Int32Array(n);
  const witnessAt = new Int32Array(n).fill(-1);
  let i = 0;
  let end = 0;
  let pos = 0;
  let posIsFirst = true;

  while (i < n) {
    while (end < n) {
      const curLen = end - i;
      if (curLen > 0 && pos + curLen < cn && corpus.charCodeAt(pos + curLen) === text.charCodeAt(end)) {
        end += 1;
        continue;
      }
      const startFrom = curLen > 0 && posIsFirst ? pos + 1 : 0;
      const found = corpus.indexOf(text.slice(i, end + 1), startFrom);
      if (found !== -1) {
        pos = found;
        posIsFirst = true;
        end += 1;
      } else {
        break;
      }
    }
    maxAt[i] = end - i;
    witnessAt[i] = end > i ? pos : -1;
    i += 1;
    if (end < i) {
      end = i;
      pos = 0;
      posIsFirst = true;
    } else {
      pos += 1;
      posIsFirst = false;
    }
  }
  return { maxAt, witnessAt };
}

function countOccurrences(haystack, needle) {
  if (!needle || !haystack) return 0;
  let count = 0;
  let idx = 0;
  while (true) {
    const found = haystack.indexOf(needle, idx);
    if (found === -1) break;
    count += 1;
    idx = found + needle.length;
  }
  return count;
}

export function traceTextProvenance(text, corpus, { countMatches = true } = {}) {
  const s = String(text ?? "");
  const c = String(corpus ?? "");
  const n = s.length;
  if (n === 0) {
    return {
      text: "",
      corpusChars: c.length,
      lcsLength: 0,
      lcsText: "",
      novel16Ratio: 1.0,
      novel32Ratio: 1.0,
      isParrot: false,
      buckets: { lt20: 0, b20_31: 0, b32_47: 0, ge48: 0 },
      factors: [],
    };
  }
  const { maxAt } = exactMaxMatches(s, c);
  let lcsLen = 0;
  let lcsIdx = 0;
  for (let i = 0; i < n; i++) {
    if (maxAt[i] > lcsLen) {
      lcsLen = maxAt[i];
      lcsIdx = i;
    }
  }
  const lcsText = lcsLen > 0 ? s.slice(lcsIdx, lcsIdx + lcsLen) : "";

  const cover = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const ml = maxAt[i];
    const stop = i + ml;
    for (let k = i; k < stop; k++) {
      if (ml > cover[k]) cover[k] = ml;
    }
  }

  let lt20 = 0;
  let b20_31 = 0;
  let b32_47 = 0;
  let ge48 = 0;
  for (let k = 0; k < n; k++) {
    const v = cover[k];
    if (v < 20) lt20++;
    else if (v < 32) b20_31++;
    else if (v < 48) b32_47++;
    else ge48++;
  }

  const cache = new Map();
  const factors = [];
  let p = 0;
  while (p < n) {
    const ml = maxAt[p];
    const step = Math.max(1, ml);
    const sub = s.slice(p, p + step);
    let cnt = 0;
    if (ml > 0) {
      if (!countMatches) {
        cnt = 1;
      } else if (cache.has(sub)) {
        cnt = cache.get(sub);
      } else {
        cnt = countOccurrences(c, sub);
        cache.set(sub, cnt);
      }
    }
    factors.push({ start: p, end: p + step, length: ml, count: cnt, text: sub });
    p += step;
  }

  let nov16 = 1.0;
  if (n >= 16) {
    const tot16 = n - 15;
    let novel = 0;
    for (let i = 0; i < tot16; i++) if (maxAt[i] < 16) novel++;
    nov16 = novel / tot16;
  } else {
    nov16 = maxAt[0] < n ? 1.0 : 0.0;
  }

  let nov32 = 1.0;
  if (n >= 32) {
    const tot32 = n - 31;
    let novel = 0;
    for (let i = 0; i < tot32; i++) if (maxAt[i] < 32) novel++;
    nov32 = novel / tot32;
  } else {
    nov32 = maxAt[0] < n ? 1.0 : 0.0;
  }

  return {
    text: s,
    corpusChars: c.length,
    lcsLength: lcsLen,
    lcsText,
    novel16Ratio: nov16,
    novel32Ratio: nov32,
    isParrot: lcsLen >= 48,
    buckets: { lt20, b20_31, b32_47, ge48 },
    factors,
  };
}
