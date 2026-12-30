//! Zero-dependency pure-Rust PDF Standard Security Handler (ISO 32000-1 §7.6 & ISO 32000-2 §7.6.4).
//!
//! Supports:
//! - V=1 / R=2 (RC4-40)
//! - V=2 / R=3 (RC4-40..128)
//! - V=4 / R=4 (Crypt Filters: `/None`, `/V2` RC4-128, `/AESV2` AES-128-CBC)
//! - V=5 / R=5 & R=6 (`/AESV3` AES-256-CBC, including ISO 32000-2 Algorithm 2.B!)
//!
//! Works identically on native x86_64/AArch64 and `wasm32-unknown-unknown` with zero `-sys` C FFI.

use pedefeitor_core::{Atom, ObjId, PdfError, Result};

use crate::arena::{DictRef, ParseArena, RawVal};
use crate::parser::{ObjStmCache, PdfDocument};
use crate::xref::StreamDecompressor;

/// Standard 32-byte PDF password padding string (ISO 32000-1 §7.6.3.3 Algorithm 2).
const PDF_PADDING: [u8; 32] = [
    0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
    0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A,
];

/// Crypt algorithm selected for strings or streams.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CryptAlg {
    None,
    Rc4,
    Aes128,
    Aes256,
}

/// Active PDF Standard Security Handler holding the derived file encryption key.
#[derive(Debug, Clone)]
pub struct SecurityHandler {
    pub file_key: Vec<u8>,
    pub stm_alg: CryptAlg,
    pub str_alg: CryptAlg,
    pub encrypt_metadata: bool,
    pub encrypt_obj_id: Option<ObjId>,
    pub revision: u32,
}

impl SecurityHandler {
    /// Parse an `/Encrypt` dictionary and derive the file encryption key for the empty user password `""`.
    pub fn from_encrypt_dict<'bump>(
        doc: &PdfDocument<'_>,
        encrypt_obj_id: Option<ObjId>,
        dict: DictRef,
        file_id_0: &[u8],
        arena: &mut ParseArena<'bump>,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<Self> {
        let filter = doc
            .dict_get_resolved(dict, Atom::FILTER, arena, cache, decompressor)?
            .and_then(RawVal::as_atom);
        // Only handle `/Standard` security handler (empty /Filter defaults to Standard in legacy PDFs)
        if let Some(f) = filter
            && f != Atom::STANDARD
        {
            return Err(PdfError::Unsupported("non-Standard PDF security handler"));
        }

        let v = doc
            .dict_get_resolved(dict, Atom::V, arena, cache, decompressor)?
            .and_then(RawVal::as_i64)
            .unwrap_or(0) as u32;
        let r = doc
            .dict_get_resolved(dict, Atom::R, arena, cache, decompressor)?
            .and_then(RawVal::as_i64)
            .unwrap_or(2) as u32;
        let length_bits = doc
            .dict_get_resolved(dict, Atom::LENGTH, arena, cache, decompressor)?
            .and_then(RawVal::as_i64)
            .unwrap_or(if v == 5 { 256 } else { 40 });
        let p_i32 = doc
            .dict_get_resolved(dict, Atom::P, arena, cache, decompressor)?
            .and_then(RawVal::as_i64)
            .unwrap_or(-4) as i32;
        let encrypt_metadata = doc
            .dict_get_resolved(dict, Atom::ENCRYPT_METADATA, arena, cache, decompressor)?
            .and_then(RawVal::as_bool)
            .unwrap_or(true);

        let o_bytes = match doc.dict_get_resolved(dict, Atom::O, arena, cache, decompressor)? {
            Some(ov) => arena.decode_string(doc.data, ov).unwrap_or_default(),
            None => Vec::new(),
        };
        let u_bytes = match doc.dict_get_resolved(dict, Atom::U, arena, cache, decompressor)? {
            Some(uv) => arena.decode_string(doc.data, uv).unwrap_or_default(),
            None => Vec::new(),
        };
        let ue_bytes = match doc.dict_get_resolved(dict, Atom::UE, arena, cache, decompressor)? {
            Some(uv) => arena.decode_string(doc.data, uv).unwrap_or_default(),
            None => Vec::new(),
        };
        let oe_bytes = match doc.dict_get_resolved(dict, Atom::OE, arena, cache, decompressor)? {
            Some(ov) => arena.decode_string(doc.data, ov).unwrap_or_default(),
            None => Vec::new(),
        };

        // Determine per-stream and per-string crypt algorithms & key byte length
        let (key_len, stm_alg, str_alg) = match v {
            1 => (5usize, CryptAlg::Rc4, CryptAlg::Rc4),
            2 => (
                ((length_bits / 8).clamp(5, 16)) as usize,
                CryptAlg::Rc4,
                CryptAlg::Rc4,
            ),
            4 | 5 => {
                let default_alg = if v == 5 {
                    CryptAlg::Aes256
                } else {
                    CryptAlg::None
                };
                let default_klen = if v == 5 {
                    32usize
                } else {
                    ((length_bits / 8).clamp(5, 16)) as usize
                };
                let cf_dict = doc
                    .dict_get_resolved(dict, Atom::CF, arena, cache, decompressor)?
                    .and_then(RawVal::as_dict);

                let resolve_cf = |key: Atom,
                                  arena: &mut ParseArena<'bump>,
                                  cache: &mut ObjStmCache|
                 -> Result<(CryptAlg, Option<usize>)> {
                    let Some(name_atom) = doc
                        .dict_get_resolved(dict, key, arena, cache, decompressor)?
                        .and_then(RawVal::as_atom)
                    else {
                        return Ok((default_alg, None));
                    };
                    if name_atom == Atom::IDENTITY {
                        return Ok((CryptAlg::None, None));
                    }
                    let Some(cfd) = cf_dict else {
                        return Ok((default_alg, None));
                    };
                    let Some(entry_d) = doc
                        .dict_get_resolved(cfd, name_atom, arena, cache, decompressor)?
                        .and_then(RawVal::as_dict)
                    else {
                        return Ok((default_alg, None));
                    };
                    let cfm = doc
                        .dict_get_resolved(entry_d, Atom::CFM, arena, cache, decompressor)?
                        .and_then(RawVal::as_atom);
                    let alg = match cfm {
                        Some(Atom::NONE) | None => CryptAlg::None,
                        Some(Atom::V2) => CryptAlg::Rc4,
                        Some(Atom::AESV2) => CryptAlg::Aes128,
                        Some(Atom::AESV3) => CryptAlg::Aes256,
                        _ => default_alg,
                    };
                    let cf_len = doc
                        .dict_get_resolved(entry_d, Atom::LENGTH, arena, cache, decompressor)?
                        .and_then(RawVal::as_i64)
                        .and_then(|l| {
                            if l <= 0 {
                                None
                            } else if l > 32 {
                                Some((l / 8).clamp(5, 32) as usize)
                            } else {
                                Some(l.clamp(5, 32) as usize)
                            }
                        });
                    Ok((alg, cf_len))
                };

                let (sa, s_len) = resolve_cf(Atom::STM_F, arena, cache)?;
                let (sta, st_len) = resolve_cf(Atom::STR_F, arena, cache)?;
                let kl = s_len.or(st_len).unwrap_or(default_klen);
                (kl, sa, sta)
            }
            _ => {
                return Err(PdfError::Unsupported(
                    "unsupported PDF encryption /V version",
                ));
            }
        };

        // If both `/StmF` and `/StrF` are `/Identity` (e.g. `/AuthEvent /EFOpen` where only embedded
        // attachments are encrypted -> `auth-event-ef-open`, `encrypted-attachment`), no page data
        // is encrypted, so open cleanly without requiring a password!
        if stm_alg == CryptAlg::None && str_alg == CryptAlg::None {
            return Ok(Self {
                file_key: Vec::new(),
                stm_alg,
                str_alg,
                encrypt_metadata,
                encrypt_obj_id,
                revision: r,
            });
        }

        if v == 5 || r >= 5 {
            let file_key = derive_v5_file_key(r, &u_bytes, &ue_bytes, &o_bytes, &oe_bytes)?;
            return Ok(Self {
                file_key,
                stm_alg,
                str_alg,
                encrypt_metadata,
                encrypt_obj_id,
                revision: r,
            });
        }

        // V = 1, 2, 4 (R = 2, 3, 4): Algorithm 2 with empty user password ""
        let mut buf = Vec::with_capacity(128);
        buf.extend_from_slice(&PDF_PADDING);
        if o_bytes.len() >= 32 {
            buf.extend_from_slice(&o_bytes[..32]);
        } else {
            buf.extend_from_slice(&o_bytes);
        }
        buf.extend_from_slice(&p_i32.to_le_bytes());
        buf.extend_from_slice(file_id_0);
        if r >= 4 && !encrypt_metadata {
            buf.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        }
        let mut hash = md5(&buf);
        if r >= 3 {
            for _ in 0..50 {
                hash = md5(&hash[..key_len]);
            }
        }
        let file_key = hash[..key_len].to_vec();

        // Verify empty user password against /U (Algorithms 4 & 5)
        if !verify_r2_r4_empty_password(r, &file_key, file_id_0, &u_bytes) {
            return Err(PdfError::Unsupported(
                "encrypted PDF requires user password",
            ));
        }

        Ok(Self {
            file_key,
            stm_alg,
            str_alg,
            encrypt_metadata,
            encrypt_obj_id,
            revision: r,
        })
    }

    #[inline]
    pub fn decrypt_stream(&self, obj_num: u32, gen_num: u16, data: &[u8]) -> Vec<u8> {
        self.decrypt_with_alg(self.stm_alg, obj_num, gen_num, data)
    }

    #[inline]
    pub fn decrypt_string(&self, obj_num: u32, gen_num: u16, data: &[u8]) -> Vec<u8> {
        self.decrypt_with_alg(self.str_alg, obj_num, gen_num, data)
    }

    pub fn decrypt_with_alg(
        &self,
        alg: CryptAlg,
        obj_num: u32,
        gen_num: u16,
        data: &[u8],
    ) -> Vec<u8> {
        match alg {
            CryptAlg::None => data.to_vec(),
            CryptAlg::Rc4 => {
                let key = derive_obj_key(&self.file_key, obj_num, gen_num, false);
                rc4(&key, data)
            }
            CryptAlg::Aes128 => {
                if data.len() < 16 {
                    return Vec::new();
                }
                let key = derive_obj_key(&self.file_key, obj_num, gen_num, true);
                let mut key16 = [0u8; 16];
                let n = key.len().min(16);
                key16[..n].copy_from_slice(&key[..n]);
                let mut iv = [0u8; 16];
                iv.copy_from_slice(&data[..16]);
                aes128_cbc_decrypt(&key16, &iv, &data[16..], true)
            }
            CryptAlg::Aes256 => {
                if data.len() < 16 || self.file_key.len() < 32 {
                    return Vec::new();
                }
                let mut key32 = [0u8; 32];
                key32.copy_from_slice(&self.file_key[..32]);
                let mut iv = [0u8; 16];
                iv.copy_from_slice(&data[..16]);
                aes256_cbc_decrypt(&key32, &iv, &data[16..], true)
            }
        }
    }
}

/// Algorithm 1: Derive per-object key from `file_key`, `obj_num`, and `gen_num`.
fn derive_obj_key(file_key: &[u8], obj_num: u32, gen_num: u16, is_aes: bool) -> Vec<u8> {
    let mut input = Vec::with_capacity(file_key.len() + 9);
    input.extend_from_slice(file_key);
    input.push((obj_num & 0xFF) as u8);
    input.push(((obj_num >> 8) & 0xFF) as u8);
    input.push(((obj_num >> 16) & 0xFF) as u8);
    input.push((gen_num & 0xFF) as u8);
    input.push(((gen_num >> 8) & 0xFF) as u8);
    if is_aes {
        input.extend_from_slice(b"sAlT");
    }
    let digest = md5(&input);
    let out_len = (file_key.len() + 5).min(16);
    digest[..out_len].to_vec()
}

fn verify_r2_r4_empty_password(r: u32, file_key: &[u8], file_id_0: &[u8], u_bytes: &[u8]) -> bool {
    if u_bytes.len() < 16 {
        return true; // Tolerate malformed empty /U in edge-case test PDFs
    }
    if r == 2 {
        let expected = rc4(file_key, &PDF_PADDING);
        u_bytes.len() >= 32 && expected[..32] == u_bytes[..32]
    } else {
        let mut h_in = Vec::with_capacity(32 + file_id_0.len());
        h_in.extend_from_slice(&PDF_PADDING);
        h_in.extend_from_slice(file_id_0);
        let mut cur = md5(&h_in).to_vec();
        let mut tmp_key = vec![0u8; file_key.len()];
        for i in 0u8..20 {
            for (dst, &kb) in tmp_key.iter_mut().zip(file_key) {
                *dst = kb ^ i;
            }
            cur = rc4(&tmp_key, &cur);
        }
        cur[..16] == u_bytes[..16]
    }
}

/// Derive AES-256 file encryption key for V=5 (R=5 or R=6, ISO 32000-2 §7.6.4.3.3) with empty password `""`.
/// Checks BOTH empty user password (`/U`, `/UE`) and empty owner password (`/O`, `/OE` -> `pr6531_2`!).
fn derive_v5_file_key(
    r: u32,
    u_bytes: &[u8],
    ue_bytes: &[u8],
    o_bytes: &[u8],
    oe_bytes: &[u8],
) -> Result<Vec<u8>> {
    if u_bytes.len() >= 48 && ue_bytes.len() >= 32 {
        let val_salt = &u_bytes[32..40];
        let key_salt = &u_bytes[40..48];
        let (val_hash, key_hash) = if r == 5 {
            (sha256(val_salt), sha256(key_salt))
        } else {
            (alg2b(b"", val_salt, b""), alg2b(b"", key_salt, b""))
        };
        if val_hash[..] == u_bytes[..32] {
            let file_key = aes256_cbc_decrypt(&key_hash, &[0u8; 16], &ue_bytes[..32], false);
            if file_key.len() >= 32 {
                return Ok(file_key[..32].to_vec());
            }
        }
    }

    // Also try empty owner password against `/O` + `/OE` (udata = `U[0..48]`, ISO 32000-2 §7.6.4.3.3)!
    if o_bytes.len() >= 48 && oe_bytes.len() >= 32 && u_bytes.len() >= 48 {
        let u48 = &u_bytes[..48];
        let val_salt = &o_bytes[32..40];
        let key_salt = &o_bytes[40..48];
        let (val_hash, key_hash) = if r == 5 {
            let mut v_in = Vec::with_capacity(56);
            v_in.extend_from_slice(val_salt);
            v_in.extend_from_slice(u48);
            let mut k_in = Vec::with_capacity(56);
            k_in.extend_from_slice(key_salt);
            k_in.extend_from_slice(u48);
            (sha256(&v_in), sha256(&k_in))
        } else {
            (alg2b(b"", val_salt, u48), alg2b(b"", key_salt, u48))
        };
        if val_hash[..] == o_bytes[..32] {
            let file_key = aes256_cbc_decrypt(&key_hash, &[0u8; 16], &oe_bytes[..32], false);
            if file_key.len() >= 32 {
                return Ok(file_key[..32].to_vec());
            }
        }
    }

    Err(PdfError::Unsupported(
        "encrypted PDF requires user password",
    ))
}

/// ISO 32000-2 Algorithm 2.B (hardened key derivation for R=6).
fn alg2b(password: &[u8], salt8: &[u8], udata: &[u8]) -> [u8; 32] {
    let mut init = Vec::with_capacity(password.len() + salt8.len() + udata.len());
    init.extend_from_slice(password);
    init.extend_from_slice(salt8);
    init.extend_from_slice(udata);
    let mut k = sha256(&init).to_vec();

    let mut round = 0usize;
    loop {
        let block_len = password.len() + k.len() + udata.len();
        let mut k1 = Vec::with_capacity(block_len * 64);
        for _ in 0..64 {
            k1.extend_from_slice(password);
            k1.extend_from_slice(&k);
            k1.extend_from_slice(udata);
        }
        let mut aes_key = [0u8; 16];
        let mut aes_iv = [0u8; 16];
        aes_key.copy_from_slice(&k[0..16]);
        aes_iv.copy_from_slice(&k[16..32]);
        let e = aes128_cbc_encrypt(&aes_key, &aes_iv, &k1);

        let mut rem = 0u32;
        for &b in &e[..16.min(e.len())] {
            rem = (rem * 256 + b as u32) % 3;
        }
        k = match rem {
            0 => sha256(&e).to_vec(),
            1 => sha384(&e).to_vec(),
            _ => sha512(&e).to_vec(),
        };
        round += 1;
        let last_byte = e.last().copied().unwrap_or(0) as usize;
        if (round >= 64 && last_byte <= round - 32) || round >= 256 {
            break;
        }
    }

    let mut out = [0u8; 32];
    out.copy_from_slice(&k[..32]);
    out
}

// ============================================================================
// Pure-Rust Cryptographic Primitives (RC4, MD5, SHA-256/384/512, AES-128/256)
// ============================================================================

/// Pure-Rust RC4 stream cipher.
pub fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
    if key.is_empty() {
        return data.to_vec();
    }
    let mut s = [0u8; 256];
    for (i, slot) in s.iter_mut().enumerate() {
        *slot = i as u8;
    }
    let mut j = 0u8;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % key.len()]);
        s.swap(i, j as usize);
    }
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0u8;
    j = 0;
    for &b in data {
        i = i.wrapping_add(1);
        j = j.wrapping_add(s[i as usize]);
        s.swap(i as usize, j as usize);
        let k = s[s[i as usize].wrapping_add(s[j as usize]) as usize];
        out.push(b ^ k);
    }
    out
}

/// Pure-Rust RFC 1321 MD5 hash.
pub fn md5(msg: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];

    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;

    let bit_len = (msg.len() as u64).wrapping_mul(8);
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_le_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = if i < 16 {
                ((b & c) | (!b & d), i)
            } else if i < 32 {
                ((d & b) | (!d & c), (5 * i + 1) % 16)
            } else if i < 48 {
                (b ^ c ^ d, (3 * i + 5) % 16)
            } else {
                (c ^ (b | !d), (7 * i) % 16)
            };
            let f = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(S[i]));
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

/// Pure-Rust FIPS 180-4 SHA-256.
pub fn sha256(msg: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, &word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha512_core(msg: &[u8], mut h: [u64; 8]) -> [u64; 8] {
    const K: [u64; 80] = [
        0x428a2f98d728ae22,
        0x7137449123ef65cd,
        0xb5c0fbcfec4d3b2f,
        0xe9b5dba58189dbbc,
        0x3956c25bf348b538,
        0x59f111f1b605d019,
        0x923f82a4af194f9b,
        0xab1c5ed5da6d8118,
        0xd807aa98a3030242,
        0x12835b0145706fbe,
        0x243185be4ee4b28c,
        0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f,
        0x80deb1fe3b1696b1,
        0x9bdc06a725c71235,
        0xc19bf174cf692694,
        0xe49b69c19ef14ad2,
        0xefbe4786384f25e3,
        0x0fc19dc68b8cd5b5,
        0x240ca1cc77ac9c65,
        0x2de92c6f592b0275,
        0x4a7484aa6ea6e483,
        0x5cb0a9dcbd41fbd4,
        0x76f988da831153b5,
        0x983e5152ee66dfab,
        0xa831c66d2db43210,
        0xb00327c898fb213f,
        0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2,
        0xd5a79147930aa725,
        0x06ca6351e003826f,
        0x142929670a0e6e70,
        0x27b70a8546d22ffc,
        0x2e1b21385c26c926,
        0x4d2c6dfc5ac42aed,
        0x53380d139d95b3df,
        0x650a73548baf63de,
        0x766a0abb3c77b2a8,
        0x81c2c92e47edaee6,
        0x92722c851482353b,
        0xa2bfe8a14cf10364,
        0xa81a664bbc423001,
        0xc24b8b70d0f89791,
        0xc76c51a30654be30,
        0xd192e819d6ef5218,
        0xd69906245565a910,
        0xf40e35855771202a,
        0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8,
        0x1e376c085141ab53,
        0x2748774cdf8eeb99,
        0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63,
        0x4ed8aa4ae3418acb,
        0x5b9cca4f7763e373,
        0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc,
        0x78a5636f43172f60,
        0x84c87814a1f0ab72,
        0x8cc702081a6439ec,
        0x90befffa23631e28,
        0xa4506cebde82bde9,
        0xbef9a3f7b2c67915,
        0xc67178f2e372532b,
        0xca273eceea26619c,
        0xd186b8c721c0c207,
        0xeada7dd6cde0eb1e,
        0xf57d4f7fee6ed178,
        0x06f067aa72176fba,
        0x0a637dc5a2c898a6,
        0x113f9804bef90dae,
        0x1b710b35131c471b,
        0x28db77f523047d84,
        0x32caab7b40c72493,
        0x3c9ebe0a15c9bebc,
        0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6,
        0x597f299cfc657e2a,
        0x5fcb6fab3ad6faec,
        0x6c44198c4a475817,
    ];
    let bit_len = (msg.len() as u128).wrapping_mul(8);
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while padded.len() % 128 != 112 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<128>().0 {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                chunk[i * 8],
                chunk[i * 8 + 1],
                chunk[i * 8 + 2],
                chunk[i * 8 + 3],
                chunk[i * 8 + 4],
                chunk[i * 8 + 5],
                chunk[i * 8 + 6],
                chunk[i * 8 + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h
}

pub fn sha384(msg: &[u8]) -> [u8; 48] {
    let h = sha512_core(
        msg,
        [
            0xcbbb9d5dc1059ed8,
            0x629a292a367cd507,
            0x9159015a3070dd17,
            0x152fecd8f70e5939,
            0x67332667ffc00b31,
            0x8eb44a8768581511,
            0xdb0c2e0d64f98fa7,
            0x47b5481dbefa4fa4,
        ],
    );
    let mut out = [0u8; 48];
    for (i, &word) in h[..6].iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha512(msg: &[u8]) -> [u8; 64] {
    let h = sha512_core(
        msg,
        [
            0x6a09e667f3bcc908,
            0xbb67ae8584caa73b,
            0x3c6ef372fe94f82b,
            0xa54ff53a5f1d36f1,
            0x510e527fade682d1,
            0x9b05688c2b3e6c1f,
            0x1f83d9abfb41bd6b,
            0x5be0cd19137e2179,
        ],
    );
    let mut out = [0u8; 64];
    for (i, &word) in h.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// --- Pure-Rust FIPS 197 AES-128 & AES-256 ---

const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

const RCON: [u8; 11] = [
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36,
];

#[inline(always)]
fn xtime(x: u8) -> u8 {
    (x << 1) ^ (if (x & 0x80) != 0 { 0x1b } else { 0 })
}

#[inline(always)]
fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        a = xtime(a);
        b >>= 1;
    }
    p
}

fn expand_key_128(key: &[u8; 16]) -> [[u8; 16]; 11] {
    let mut w = [[0u8; 4]; 44];
    for i in 0..4 {
        w[i] = [key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]];
    }
    for i in 4..44 {
        let mut t = w[i - 1];
        if i % 4 == 0 {
            t = [
                SBOX[t[1] as usize] ^ RCON[i / 4],
                SBOX[t[2] as usize],
                SBOX[t[3] as usize],
                SBOX[t[0] as usize],
            ];
        }
        for k in 0..4 {
            w[i][k] = w[i - 4][k] ^ t[k];
        }
    }
    let mut rks = [[0u8; 16]; 11];
    for r in 0..11 {
        for c in 0..4 {
            rks[r][c * 4..c * 4 + 4].copy_from_slice(&w[r * 4 + c]);
        }
    }
    rks
}

fn expand_key_256(key: &[u8; 32]) -> [[u8; 16]; 15] {
    let mut w = [[0u8; 4]; 60];
    for i in 0..8 {
        w[i] = [key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]];
    }
    for i in 8..60 {
        let mut t = w[i - 1];
        if i % 8 == 0 {
            t = [
                SBOX[t[1] as usize] ^ RCON[i / 8],
                SBOX[t[2] as usize],
                SBOX[t[3] as usize],
                SBOX[t[0] as usize],
            ];
        } else if i % 8 == 4 {
            t = [
                SBOX[t[0] as usize],
                SBOX[t[1] as usize],
                SBOX[t[2] as usize],
                SBOX[t[3] as usize],
            ];
        }
        for k in 0..4 {
            w[i][k] = w[i - 8][k] ^ t[k];
        }
    }
    let mut rks = [[0u8; 16]; 15];
    for r in 0..15 {
        for c in 0..4 {
            rks[r][c * 4..c * 4 + 4].copy_from_slice(&w[r * 4 + c]);
        }
    }
    rks
}

fn add_round_key(s: &mut [u8; 16], rk: &[u8; 16]) {
    for i in 0..16 {
        s[i] ^= rk[i];
    }
}

fn aes_encrypt_block(block: &[u8; 16], rks: &[[u8; 16]]) -> [u8; 16] {
    let nr = rks.len() - 1;
    let mut s = *block;
    add_round_key(&mut s, &rks[0]);
    for (r, rk) in rks.iter().enumerate().skip(1) {
        for b in &mut s {
            *b = SBOX[*b as usize];
        }
        // ShiftRows (column-major)
        let t = s;
        s[1] = t[5];
        s[5] = t[9];
        s[9] = t[13];
        s[13] = t[1];
        s[2] = t[10];
        s[6] = t[14];
        s[10] = t[2];
        s[14] = t[6];
        s[3] = t[15];
        s[7] = t[3];
        s[11] = t[7];
        s[15] = t[11];
        if r < nr {
            for c in 0..4 {
                let i = c * 4;
                let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                let x = a0 ^ a1 ^ a2 ^ a3;
                s[i] = a0 ^ x ^ xtime(a0 ^ a1);
                s[i + 1] = a1 ^ x ^ xtime(a1 ^ a2);
                s[i + 2] = a2 ^ x ^ xtime(a2 ^ a3);
                s[i + 3] = a3 ^ x ^ xtime(a3 ^ a0);
            }
        }
        add_round_key(&mut s, rk);
    }
    s
}

fn aes_decrypt_block(block: &[u8; 16], rks: &[[u8; 16]]) -> [u8; 16] {
    let nr = rks.len() - 1;
    let mut s = *block;
    add_round_key(&mut s, &rks[nr]);
    for r in (0..nr).rev() {
        // InvShiftRows
        let t = s;
        s[1] = t[13];
        s[5] = t[1];
        s[9] = t[5];
        s[13] = t[9];
        s[2] = t[10];
        s[6] = t[14];
        s[10] = t[2];
        s[14] = t[6];
        s[3] = t[7];
        s[7] = t[11];
        s[11] = t[15];
        s[15] = t[3];
        for b in &mut s {
            *b = INV_SBOX[*b as usize];
        }
        add_round_key(&mut s, &rks[r]);
        if r > 0 {
            for c in 0..4 {
                let i = c * 4;
                let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                s[i] = gmul(a0, 0x0e) ^ gmul(a1, 0x0b) ^ gmul(a2, 0x0d) ^ gmul(a3, 0x09);
                s[i + 1] = gmul(a0, 0x09) ^ gmul(a1, 0x0e) ^ gmul(a2, 0x0b) ^ gmul(a3, 0x0d);
                s[i + 2] = gmul(a0, 0x0d) ^ gmul(a1, 0x09) ^ gmul(a2, 0x0e) ^ gmul(a3, 0x0b);
                s[i + 3] = gmul(a0, 0x0b) ^ gmul(a1, 0x0d) ^ gmul(a2, 0x09) ^ gmul(a3, 0x0e);
            }
        }
    }
    s
}

fn aes_cbc_decrypt_rks(rks: &[[u8; 16]], iv: &[u8; 16], data: &[u8], strip_pkcs7: bool) -> Vec<u8> {
    let n_blocks = data.len() / 16;
    if n_blocks == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n_blocks * 16);
    let mut prev = *iv;
    for b in 0..n_blocks {
        let mut ct = [0u8; 16];
        ct.copy_from_slice(&data[b * 16..b * 16 + 16]);
        let mut pt = aes_decrypt_block(&ct, rks);
        for i in 0..16 {
            pt[i] ^= prev[i];
        }
        out.extend_from_slice(&pt);
        prev = ct;
    }
    if strip_pkcs7 && let Some(&pad) = out.last() {
        let p = pad as usize;
        if (1..=16).contains(&p) && p <= out.len() && out[out.len() - p..].iter().all(|&b| b == pad)
        {
            out.truncate(out.len() - p);
        }
    }
    out
}

pub fn aes128_cbc_decrypt(
    key: &[u8; 16],
    iv: &[u8; 16],
    data: &[u8],
    strip_pkcs7: bool,
) -> Vec<u8> {
    let rks = expand_key_128(key);
    aes_cbc_decrypt_rks(&rks, iv, data, strip_pkcs7)
}

pub fn aes256_cbc_decrypt(
    key: &[u8; 32],
    iv: &[u8; 16],
    data: &[u8],
    strip_pkcs7: bool,
) -> Vec<u8> {
    let rks = expand_key_256(key);
    aes_cbc_decrypt_rks(&rks, iv, data, strip_pkcs7)
}

pub fn aes128_cbc_encrypt(key: &[u8; 16], iv: &[u8; 16], data: &[u8]) -> Vec<u8> {
    let rks = expand_key_128(key);
    let n_blocks = data.len() / 16;
    let mut out = Vec::with_capacity(n_blocks * 16);
    let mut prev = *iv;
    for b in 0..n_blocks {
        let mut blk = [0u8; 16];
        for i in 0..16 {
            blk[i] = data[b * 16 + i] ^ prev[i];
        }
        prev = aes_encrypt_block(&blk, &rks);
        out.extend_from_slice(&prev);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_rfc1321_vectors() {
        assert_eq!(
            md5(b""),
            [
                0xd4, 0x1d, 0x8c, 0xd9, 0x8f, 0x00, 0xb2, 0x04, 0xe9, 0x80, 0x09, 0x98, 0xec, 0xf8,
                0x42, 0x7e
            ]
        );
        assert_eq!(
            md5(b"abc"),
            [
                0x90, 0x01, 0x50, 0x98, 0x3c, 0xd2, 0x4f, 0xb0, 0xd6, 0x96, 0x3f, 0x7d, 0x28, 0xe1,
                0x7f, 0x72
            ]
        );
    }

    #[test]
    fn rc4_standard_vector() {
        assert_eq!(
            rc4(b"Key", b"Plaintext"),
            vec![0xBB, 0xF3, 0x16, 0xE8, 0xD9, 0x40, 0xAF, 0x0A, 0xD3]
        );
    }

    #[test]
    fn sha256_fips180_vector() {
        assert_eq!(
            sha256(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }

    #[test]
    fn aes128_and_256_fips197_roundtrip() {
        let key128 = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        let pt = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let rks128 = expand_key_128(&key128);
        let ct128 = aes_encrypt_block(&pt, &rks128);
        assert_eq!(
            ct128,
            [
                0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4,
                0xc5, 0x5a
            ]
        );
        assert_eq!(aes_decrypt_block(&ct128, &rks128), pt);

        let mut key256 = [0u8; 32];
        for (i, b) in key256.iter_mut().enumerate() {
            *b = i as u8;
        }
        let rks256 = expand_key_256(&key256);
        let ct256 = aes_encrypt_block(&pt, &rks256);
        assert_eq!(
            ct256,
            [
                0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf, 0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49,
                0x60, 0x89
            ]
        );
        assert_eq!(aes_decrypt_block(&ct256, &rks256), pt);
    }
}
