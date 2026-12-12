// Microsoft Edge Read Aloud 的 v2 `Sec-MS-GEC` token。
//
// 2026 年 10 月起微软只接受 v2 token：格式为 `<16 hex 的 CS64>-<64 hex 的 SHA-256>`，
// 且 `Sec-MS-GEC-Version` 前缀必须是 `2-`。v1 的普通 SHA-256 会被握手 403 拒绝，
// 客户端因此在探测阶段失败、整个 Edge 引擎显示为灰色（语音全 disabled）。
//
// 这里的 SHA-256 不是标准实现：初始状态、消息调度和部分轮常量都被替换过，还叠加了
// 一轮 CS64 摘要。不要"简化"成 crypto.subtle.digest，那样算出的 token 一定不对。
//
// 算法来源：rany2/edge-tts PR #492（v2 token support）。

const MASK32 = 0xffffffffn;
const u32 = (x: bigint): bigint => BigInt.asUintN(32, x);

const SHA256_INITIAL: readonly bigint[] = [
  0x6a09e667n, 0xbb67ae85n, 0x3c6ef372n, 0xa54ff53an, 0x510e527fn, 0x9b05688cn, 0x1f83d9abn, 0x5be0cd19n,
];
const SHA256_STATE: readonly bigint[] = [
  0xfd9fbea2n, 0x91243ce7n, 0xbe499094n, 0xcd2e1e0an, 0x6c006f49n, 0x04bd35abn, 0xfeb0a7e4n, 0x03effbd2n,
];
const SHA256_SCHEDULE: readonly bigint[] = [
  0xeb24bf9en, 0x1558691fn, 0xa0c09ee2n, 0x0cfa32ban, 0xa622ee8cn, 0xd1dd9491n, 0xc0dd25a0n,
  0xf9e70ab6n, 0xf0c31573n, 0x7058ce4en, 0x7188e606n, 0x00e5ab33n, 0xd258b060n, 0x72766564n,
];
const SHA256_ROUND_CONSTANTS: readonly bigint[] = [
  0x428a2f98n, 0x71374491n, 0xb5c0fbcfn, 0xe9b5dba5n, 0x3956c25bn, 0x59f111f1n, 0x923f82a4n, 0xab1c5ed5n,
  0xd807aa98n, 0x12835b01n, 0x243185ben, 0x550c7dc3n, 0x72be5d74n, 0x80deb1fen, 0x9bdc06a7n, 0xc19bf174n,
  0xe49b69c1n, 0xefbe4786n, 0x0fc19dc6n, 0x240ca1ccn, 0x2de92c6fn, 0x4a7484aan, 0x5cb0a9dcn, 0x76f988dan,
  0x983e5152n, 0xa831c66dn, 0xb00327c8n, 0xbf597fc7n, 0xc6e00bf3n, 0xd5a79147n, 0x06ca6351n, 0x14292967n,
  0x27b70a85n, 0x2e1b2138n, 0x4d2c6dfcn, 0x53380d13n, 0x650a7354n, 0x766a0abbn, 0x81c2c92en, 0x92722c85n,
  0xa2bfe8a1n, 0xa81a664bn, 0xc24b8b70n, 0xc76c51a3n, 0xd192e819n, 0xd6990624n, 0xf40e3585n, 0x106aa070n,
  0x19a4c116n, 0x1e376c08n, 0x2748774cn, 0x34b0bcb5n, 0x391c0cb3n, 0x4ed8aa4an, 0x5b9cca4fn, 0x682e6ff3n,
  0x748f82een, 0x78a5636fn, 0x84c87814n, 0x8cc70208n, 0x90befffan, 0xa4506cebn, 0xbef9a3f7n, 0xc67178f2n,
];
const SHA256_ADJUSTMENT = 0xc9dc06a7n;
const SHA256_BLOCK_CONSTANTS: readonly bigint[] = [
  ...SHA256_ROUND_CONSTANTS.slice(0, 14),
  SHA256_ADJUSTMENT,
  ...SHA256_ROUND_CONSTANTS.slice(15),
];
const SIGMA0_ADJUSTMENT = 0x059c0b80n;
const SIGMA1_ADJUSTMENT = 0x000b92c0n;

const CS64_COEFFICIENTS: readonly (readonly [bigint, bigint])[] = [
  [0xe82e91b1n, 0xb32700d0n], [0x44de24c6n, 0x88dff51dn], [0x3beb65bcn, 0x29514038n], [0xc89c5933n, 0xb328cbdfn],
  [0x8d1ec211n, 0xd405b4d5n], [0x314ef5d5n, 0x26e55f3cn], [0xe92491b1n, 0x607801c6n], [0xf0a5b9d5n, 0x82b2c1fbn],
  [0x06064cf3n, 0xfa51a3dan], [0xda79fa60n, 0x207cc464n], [0xbed20560n, 0x3c3c74f3n], [0x89f9c9f8n, 0xd2d14b61n],
  [0x35fa38c6n, 0xbb04a2c1n], [0xcb49e3c6n, 0xc5626167n],
];
const CS64_FACTOR = 0x82893933n;
const CS64_ADJUSTMENT0 = 0xf2f90b1an;
const CS64_ADJUSTMENT1 = 0x0b1a0000n;

const WIN_EPOCH_OFFSET = 11644473600; // 1601-01-01 到 1970-01-01 的秒数
const TRUSTED_CLIENT_TOKEN = '6A5AA1D4EAFF4E9FB37E23D68491D6F4';

const rotl16 = (v: bigint): bigint => u32((u32(v) << 16n) | (u32(v) >> 16n));

const readU32BE = (d: Uint8Array, o: number): number =>
  ((d[o]! << 24) | (d[o + 1]! << 16) | (d[o + 2]! << 8) | d[o + 3]!) >>> 0;
const readU32LE = (d: Uint8Array, o: number): number =>
  (d[o]! | (d[o + 1]! << 8) | (d[o + 2]! << 16) | (d[o + 3]! << 24)) >>> 0;

/** 按小端 32 位分组成词，补零到 4 字节并对齐到偶数个词。 */
function wordsLe4Even(data: Uint8Array): number[] {
  const padded = data.length + ((4 - (data.length % 4)) % 4);
  if (padded === 0) return [];
  const words: number[] = [];
  for (let i = 0; i < padded; i += 4) {
    const o = i;
    words.push(
      (data[o] ?? 0) |
        ((data[o + 1] ?? 0) << 8) |
        ((data[o + 2] ?? 0) << 16) |
        ((data[o + 3] ?? 0) << 24),
    );
  }
  return words.map((w) => w >>> 0).concat(words.length % 2 ? [0] : []);
}

const sigma0 = (v: bigint): bigint =>
  u32((v >> 7n) ^ (v << 25n) ^ (v >> 18n) ^ (v << 14n) ^ (v >> 3n));
const sigma1 = (v: bigint): bigint =>
  u32((v >> 17n) ^ (v << 15n) ^ (v >> 19n) ^ (v << 13n) ^ (v >> 10n));

/** 跑 SHA-256 轮函数；firstRound=14 时用被替换过的首块常量续算。 */
function sha256Rounds(state: readonly bigint[], words: readonly bigint[], firstRound = 0): bigint[] {
  let [a, b, c, d, e, f, g, h] = state as [bigint, bigint, bigint, bigint, bigint, bigint, bigint, bigint];
  const constants = firstRound === 14 ? SHA256_BLOCK_CONSTANTS : SHA256_ROUND_CONSTANTS;
  const aligned = Math.min(64, Math.floor((firstRound + 7) / 8) * 8);

  for (let index = firstRound; index < aligned; index++) {
    const rotE = e * 0x100000001n;
    const rotA = a * 0x100000001n;
    const t1 =
      h +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (g ^ (e & (f ^ g))) +
      constants[index]! +
      words[index]!;
    const t2 = ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((a & b) | (c & (a | b)));
    [a, b, c, d, e, f, g, h] = [u32(t1 + t2), a, b, c, u32(d + t1), e, f, g];
  }

  // 每 8 轮工作寄存器名回到原顺序：只更新两个寄存器，其余靠改写下标轮换角色。
  for (let index = aligned; index < 64; index += 8) {
    let rotE = e * 0x100000001n;
    let rotA = a * 0x100000001n;
    let t1 =
      h +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (g ^ (e & (f ^ g))) +
      constants[index]! +
      words[index]!;
    d = u32(d + t1);
    h = u32(t1 + ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((a & b) | (c & (a | b))));

    rotE = d * 0x100000001n;
    rotA = h * 0x100000001n;
    t1 =
      g +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (f ^ (d & (e ^ f))) +
      constants[index + 1]! +
      words[index + 1]!;
    c = u32(c + t1);
    g = u32(t1 + ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((h & a) | (b & (h | a))));

    rotE = c * 0x100000001n;
    rotA = g * 0x100000001n;
    t1 =
      f +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (e ^ (c & (d ^ e))) +
      constants[index + 2]! +
      words[index + 2]!;
    b = u32(b + t1);
    f = u32(t1 + ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((g & h) | (a & (g | h))));

    rotE = b * 0x100000001n;
    rotA = f * 0x100000001n;
    t1 =
      e +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (d ^ (b & (c ^ d))) +
      constants[index + 3]! +
      words[index + 3]!;
    a = u32(a + t1);
    e = u32(t1 + ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((f & g) | (h & (f | g))));

    rotE = a * 0x100000001n;
    rotA = e * 0x100000001n;
    t1 =
      d +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (c ^ (a & (b ^ c))) +
      constants[index + 4]! +
      words[index + 4]!;
    h = u32(h + t1);
    d = u32(t1 + ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((e & f) | (g & (e | f))));

    rotE = h * 0x100000001n;
    rotA = d * 0x100000001n;
    t1 =
      c +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (b ^ (h & (a ^ b))) +
      constants[index + 5]! +
      words[index + 5]!;
    g = u32(g + t1);
    c = u32(t1 + ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((d & e) | (f & (d | e))));

    rotE = g * 0x100000001n;
    rotA = c * 0x100000001n;
    t1 =
      b +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (a ^ (g & (h ^ a))) +
      constants[index + 6]! +
      words[index + 6]!;
    f = u32(f + t1);
    b = u32(t1 + ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((c & d) | (e & (c | d))));

    rotE = f * 0x100000001n;
    rotA = b * 0x100000001n;
    t1 =
      a +
      ((rotE >> 6n) ^ (rotE >> 11n) ^ (rotE >> 25n)) +
      (h ^ (f & (g ^ h))) +
      constants[index + 7]! +
      words[index + 7]!;
    e = u32(e + t1);
    a = u32(t1 + ((rotA >> 2n) ^ (rotA >> 13n) ^ (rotA >> 22n)) + ((b & c) | (d & (b | c))));
  }

  return [a, b, c, d, e, f, g, h];
}

function expandSchedule(words: bigint[], firstWord = 16): void {
  for (let index = firstWord; index < 64; index++) {
    const x = words[index - 2]!;
    const y = words[index - 15]!;
    // 旋转的进位留到最后的加法再截断，结果的低 32 位不变。
    const s1 = (x >> 17n) ^ (x << 15n) ^ (x >> 19n) ^ (x << 13n) ^ (x >> 10n);
    const s0 = (y >> 7n) ^ (y << 25n) ^ (y >> 18n) ^ (y << 14n) ^ (y >> 3n);
    words.push(u32(s1 + words[index - 7]! + s0 + words[index - 16]!));
  }
}

/** 用前 7 字节重置过的初始状态；不是标准 SHA-256 的 IV。 */
function sha256Init(data: Uint8Array): bigint[] {
  const words: bigint[] = new Array(14).fill(0n);
  const head = (o: number, len: number): bigint => {
    let v = 0n;
    for (let i = 0; i < len; i++) v = (v << 8n) | BigInt(data[o + i] ?? 0);
    return v;
  };
  words.push(head(0, 3));
  words.push(head(3, 4));

  for (let index = 16; index < 30; index++) {
    let value = SHA256_SCHEDULE[index - 16]!;
    if (index - 2 >= 14) {
      value += index === 16 ? sigma1(words[index - 2]!) ^ SIGMA1_ADJUSTMENT : sigma1(words[index - 2]!);
    }
    if (index - 7 >= 14) value += words[index - 7]!;
    if (index - 15 >= 14) {
      value += index === 29 ? sigma0(words[index - 15]!) ^ SIGMA0_ADJUSTMENT : sigma0(words[index - 15]!);
    }
    words.push(u32(value));
  }
  words.push(
    u32(
      sigma1(words[28]!) +
        words[23]! +
        sigma0(words[15]!) +
        words[14]! +
        SHA256_ADJUSTMENT -
        SHA256_ROUND_CONSTANTS[14]!,
    ),
  );

  expandSchedule(words, 31);
  const working = sha256Rounds(SHA256_STATE, words, 14);
  return SHA256_INITIAL.map((x, i) => u32(x + working[i]!));
}

function sha256Digest(data: Uint8Array): Uint8Array {
  if (data.length < 7) throw new Error('Token salt must contain at least seven bytes');
  const length = 57 + data.length;
  const padLen = (((55 - length) % 64) + 64) % 64;
  const padded = new Uint8Array(data.length - 7 + 1 + padLen + 8);
  padded.set(data.subarray(7), 0);
  padded[data.length - 7] = 0x80;
  new DataView(padded.buffer).setUint32(padded.length - 4, length * 8, false);

  let state = sha256Init(data.subarray(0, 7));
  for (let offset = 0; offset < padded.length; offset += 64) {
    const words: bigint[] = [];
    for (let i = 0; i < 16; i++) words.push(BigInt(readU32BE(padded, offset + i * 4)));
    expandSchedule(words);
    const working = sha256Rounds(state, words);
    state = state.map((x, i) => u32(x + working[i]!));
  }

  const out = new Uint8Array(32);
  const view = new DataView(out.buffer);
  state.forEach((v, i) => view.setUint32(i * 4, Number(v), false));
  return out;
}

function cs64Digest(data: Uint8Array, digest: Uint8Array): [bigint, bigint] {
  const keyA = BigInt(readU32LE(digest, 0) | 1);
  const keyB = BigInt(readU32LE(digest, 4) | 1);
  const factors = [u32(keyA * CS64_FACTOR), u32(keyB * CS64_FACTOR)];

  const terms: bigint[] = CS64_COEFFICIENTS.map(([coefficient], i) => u32(coefficient * factors[i % 2]!));
  const offsets: bigint[] = CS64_COEFFICIENTS.map(([, offset]) => offset);

  const words = wordsLe4Even(new Uint8Array([0, ...data]));
  words.forEach((word, index) => {
    const w = BigInt(word);
    const key = index % 2 === 0 ? keyA : keyB;
    let term = u32(w * key);
    let offset = u32(rotl16(w) * (index % 2 === 0 ? 0xef0569fbn : 0xc31713dbn));
    if (index === 0) {
      term = u32(term + CS64_ADJUSTMENT0 * factors[0]!);
      offset = u32(offset + CS64_ADJUSTMENT1);
    }
    terms.push(term);
    offsets.push(offset);
  });

  let swapAcc = 0n;
  let swapLast = 0n;
  let state = 0n;
  let acc = 0n;
  for (let index = 0; index < terms.length; index += 2) {
    const x = terms[index]!;
    const y = terms[index + 1]!;

    let t = rotl16(offsets[index]! + x);
    let q = u32(t * 0x76f50f34n);
    swapAcc += u32(rotl16(q) * 0xc3efea97n + q);
    t = rotl16(offsets[index + 1]! + y);
    q = u32(t * 0x1881ce3cn);
    swapLast = u32(rotl16(q) * 0x35bd1ec9n + q);
    swapAcc = u32(swapAcc + swapLast);

    state = u32(state * keyA + x);
    state = u32(rotl16(state) * 0xcf98b111n);
    state = u32(rotl16(state) * 0x87085b9fn);
    state = u32(rotl16(state) * 0x12ceb96dn);
    state = u32(rotl16(state) * 0x257e1d83n);
    acc += state;
    t = u32(state * keyB + y);
    t = u32(rotl16(t) * 0xa27416f5n);
    t = u32(rotl16(t) * 0xd38396ffn);
    state = u32(rotl16(u32(rotl16(t) * 0x7c932b89n)) * 0xbfa49f69n);
    acc = u32(acc + state);
  }

  return [u32(swapLast ^ state), u32(swapAcc ^ acc)];
}

const toHex = (bytes: Uint8Array): string =>
  Array.from(bytes, (b) => b.toString(16).padStart(2, '0'))
    .join('')
    .toUpperCase();

const u32ToHexLe = (value: bigint): string => {
  const buf = new Uint8Array(4);
  new DataView(buf.buffer).setUint32(0, Number(u32(value)), true);
  return toHex(buf);
};

/**
 * 生成 v2 Sec-MS-GEC token，形如 `<CS64 16 hex>-<SHA-256 64 hex>`。
 * 时间按 Windows file time、5 分钟取整后再哈希（与微软服务端的窗口一致）。
 */
export function generateSecMsGecV2(atSeconds: number = Date.now() / 1000): string {
  let ticks = Math.floor(atSeconds) + WIN_EPOCH_OFFSET;
  ticks -= ticks % 300;
  // 故意走浮点运算：参考实现用的是 double，token 必须逐位一致。
  ticks = ticks * (1e9 / 100);
  const salt = new TextEncoder().encode(`${ticks.toFixed(0)}${TRUSTED_CLIENT_TOKEN}`);

  const digest = sha256Digest(salt);
  const [a, b] = cs64Digest(salt, digest);
  return `${u32ToHexLe(a)}${u32ToHexLe(b)}-${toHex(digest)}`;
}

export { TRUSTED_CLIENT_TOKEN };
