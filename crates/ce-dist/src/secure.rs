//! Hardened transport for `ce-dist` (Wave-3 RT-21 P0 fixes).
//!
//! 1. **Auth**: every RPC carries an Ed25519 signature over
//!    `ce-dist/v1 \n METHOD \n PATH \n ts \n nonce \n sha256(body)` made by a key whose 32-byte public key
//!    (the same primitive as a `ce-identity` NodeId / `ce-cap` issuer) is in the server's trust set.
//!    Fail closed: a server with an empty trust set refuses to start. No `Access-Control-Allow-Origin`.
//! 2. **Validation**: finite (no NaN/Inf) scales and tensors, checked dims, checked arithmetic.
//! 3. **Bounds**: `MAX_BODY_BYTES`, header limits, socket timeouts, no `unwrap`/slice panics on wire data.
//! 4. **Failover**: stage-1 peers come from `ce-scale status` (emergent discovery), never a hardcoded IP.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use sha2::{Digest, Sha256};

pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_RESPONSE_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_LINE_BYTES: u64 = 8 * 1024;
pub const MAX_HEADERS: usize = 64;
pub const MAX_SKEW_SECS: u64 = 60;
pub const MAX_SEEN_NONCES: usize = 16_384;
pub const MAX_ACT_ELEMS: usize = 32 * 1024 * 1024;
pub const SERVER_IO_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Debug, PartialEq, Eq)]
pub struct HttpErr(pub u16, pub &'static str);

impl HttpErr {
    pub fn status_line(&self) -> String {
        let text = match self.0 {
            400 => "Bad Request",
            401 => "Unauthorized",
            404 => "Not Found",
            405 => "Method Not Allowed",
            408 => "Request Timeout",
            409 => "Conflict",
            413 => "Payload Too Large",
            429 => "Too Many Requests",
            431 => "Request Header Fields Too Large",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            _ => "Error",
        };
        format!("{} {}", self.0, text)
    }
}

#[derive(Debug, Default)]
pub struct HttpReq {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpReq {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

fn read_bounded_line<R: BufRead>(r: &mut R) -> Result<String, HttpErr> {
    let mut buf = Vec::new();
    let n = r
        .by_ref()
        .take(MAX_LINE_BYTES + 1)
        .read_until(b'\n', &mut buf)
        .map_err(|_| HttpErr(408, "read error"))?;
    if n == 0 {
        return Err(HttpErr(400, "eof"));
    }
    if n as u64 > MAX_LINE_BYTES {
        return Err(HttpErr(431, "line too long"));
    }
    String::from_utf8(buf).map_err(|_| HttpErr(400, "non-utf8 header"))
}

/// Parse one HTTP/1.1 request with hard limits. Never panics, never allocates more than `max_body`.
pub fn read_request<R: BufRead>(r: &mut R, max_body: usize) -> Result<HttpReq, HttpErr> {
    let line = read_bounded_line(r)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().ok_or(HttpErr(400, "no method"))?.to_string();
    let path = parts.next().ok_or(HttpErr(400, "no path"))?.to_string();
    let mut req = HttpReq { method, path, ..Default::default() };
    let mut clen: Option<usize> = None;
    loop {
        let l = read_bounded_line(r)?;
        if l == "\r\n" || l == "\n" {
            break;
        }
        if req.headers.len() >= MAX_HEADERS {
            return Err(HttpErr(431, "too many headers"));
        }
        let (k, v) = l.split_once(':').ok_or(HttpErr(400, "bad header"))?;
        let (k, v) = (k.trim().to_string(), v.trim().to_string());
        if k.eq_ignore_ascii_case("content-length") {
            let n: usize = v.parse().map_err(|_| HttpErr(400, "bad content-length"))?;
            if clen.is_some_and(|prev| prev != n) {
                return Err(HttpErr(400, "conflicting content-length"));
            }
            clen = Some(n);
        }
        if k.eq_ignore_ascii_case("transfer-encoding") {
            return Err(HttpErr(400, "transfer-encoding unsupported"));
        }
        req.headers.push((k, v));
    }
    let n = clen.unwrap_or(0);
    if n > max_body {
        return Err(HttpErr(413, "body too large"));
    }
    let mut body = vec![0u8; n];
    r.read_exact(&mut body).map_err(|_| HttpErr(400, "short body"))?;
    req.body = body;
    Ok(req)
}

/// Response: no CORS header (browsers must not be able to drive these RPCs).
pub fn write_response(w: &mut impl Write, status: &str, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    w.write_all(hdr.as_bytes())?;
    w.write_all(body)?;
    w.flush()
}

// ── hex / keys ──────────────────────────────────────────────────────────────

pub fn to_hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn from_hex(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    if s.len() % 2 != 0 || !s.is_ascii() {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect()
}

fn from_hex_n<const N: usize>(s: &str) -> Option<[u8; N]> {
    from_hex(s)?.try_into().ok()
}

fn urandom<const N: usize>() -> std::io::Result<[u8; N]> {
    let mut b = [0u8; N];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut b)?;
    Ok(b)
}

fn home_file(name: &str) -> Option<std::path::PathBuf> {
    std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".ce").join(name))
}

/// Client identity: `CE_DIST_KEY` (64 hex chars) or `~/.ce/dist-key` (created 0600 on first use).
pub fn load_or_create_key() -> Result<SigningKey, String> {
    if let Ok(h) = std::env::var("CE_DIST_KEY") {
        let seed = from_hex_n::<32>(&h).ok_or("CE_DIST_KEY must be 64 hex chars")?;
        return Ok(SigningKey::from_bytes(&seed));
    }
    let path = home_file("dist-key").ok_or("HOME unset")?;
    if let Ok(h) = std::fs::read_to_string(&path) {
        let seed = from_hex_n::<32>(&h).ok_or("bad ~/.ce/dist-key")?;
        return Ok(SigningKey::from_bytes(&seed));
    }
    let seed = urandom::<32>().map_err(|e| e.to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(|e| e.to_string())?;
        f.write_all(to_hex(&seed).as_bytes()).map_err(|e| e.to_string())?;
    }
    #[cfg(not(unix))]
    std::fs::write(&path, to_hex(&seed)).map_err(|e| e.to_string())?;
    Ok(SigningKey::from_bytes(&seed))
}

// ── Ed25519 request auth ────────────────────────────────────────────────────

#[derive(Debug, PartialEq, Eq)]
pub enum AuthErr {
    Missing,
    Malformed,
    UntrustedKey,
    Stale,
    Replay,
    BadSignature,
    RateLimited,
}

pub fn signing_message(method: &str, path: &str, ts: u64, nonce_hex: &str, body: &[u8]) -> Vec<u8> {
    let bh = Sha256::digest(body);
    format!("ce-dist/v1\n{method}\n{path}\n{ts}\n{nonce_hex}\n{}", to_hex(&bh)).into_bytes()
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Headers a client attaches to a request.
pub fn sign_request(sk: &SigningKey, method: &str, path: &str, body: &[u8]) -> Vec<(&'static str, String)> {
    let nonce = urandom::<16>().unwrap_or([0u8; 16]);
    sign_request_with(sk, method, path, body, now_secs(), &to_hex(&nonce))
}

pub fn sign_request_with(
    sk: &SigningKey,
    method: &str,
    path: &str,
    body: &[u8],
    ts: u64,
    nonce_hex: &str,
) -> Vec<(&'static str, String)> {
    let sig = sk.sign(&signing_message(method, path, ts, nonce_hex, body));
    vec![
        ("X-CE-Id", to_hex(sk.verifying_key().as_bytes())),
        ("X-CE-Ts", ts.to_string()),
        ("X-CE-Nonce", nonce_hex.to_string()),
        ("X-CE-Sig", to_hex(&sig.to_bytes())),
    ]
}

struct ReplayCache {
    entries: HashMap<([u8; 32], String), u64>,
    per_key: HashMap<[u8; 32], usize>,
    /// Strictly monotonic FIFO ordered by `t0` (monotonic arrival timestamp).
    /// Any request accepted at `t0` had `ts <= t0 + MAX_SKEW_SECS`, so once
    /// `effective_now > t0 + 2 * MAX_SKEW_SECS`, any replay is rejected as `Stale`.
    order: VecDeque<(u64, ([u8; 32], String))>,
    max_entries: usize,
    max_per_key: usize,
    max_now: u64,
}

impl ReplayCache {
    fn new(max_entries: usize, max_per_key: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: HashMap::new(),
            per_key: HashMap::new(),
            order: VecDeque::new(),
            max_entries: cap,
            max_per_key: max_per_key.clamp(1, cap),
            max_now: 0,
        }
    }

    /// Strict amortized O(1) expiry + global & per-key hard caps (ZERO O(N) `retain()` scans under Mutex).
    /// Also checks `ts` against monotonic `t0 = now.max(self.max_now)` so backward NTP jumps cannot reopen replays.
    fn check_and_insert(&mut self, pk: [u8; 32], nonce: &str, ts: u64, now: u64) -> Result<(), AuthErr> {
        let t0 = now.max(self.max_now);
        self.max_now = t0;
        if t0.abs_diff(ts) > MAX_SKEW_SECS {
            return Err(AuthErr::Stale);
        }
        while let Some(&(front_t0, _)) = self.order.front() {
            if t0.saturating_sub(front_t0) > 2 * MAX_SKEW_SECS {
                if let Some((old_t0, old_key)) = self.order.pop_front() {
                    if self.entries.get(&old_key).copied() == Some(old_t0) {
                        self.entries.remove(&old_key);
                        if let Some(cnt) = self.per_key.get_mut(&old_key.0) {
                            *cnt = cnt.saturating_sub(1);
                            if *cnt == 0 {
                                self.per_key.remove(&old_key.0);
                            }
                        }
                    }
                }
            } else {
                break;
            }
        }
        let key = (pk, nonce.to_string());
        if self.entries.contains_key(&key) {
            return Err(AuthErr::Replay);
        }
        let key_count = self.per_key.get(&pk).copied().unwrap_or(0);
        if self.entries.len() >= self.max_entries || key_count >= self.max_per_key {
            return Err(AuthErr::RateLimited);
        }
        self.entries.insert(key.clone(), t0);
        *self.per_key.entry(pk).or_insert(0) += 1;
        self.order.push_back((t0, key));
        Ok(())
    }
}

pub struct Auth {
    trusted: HashSet<[u8; 32]>,
    seen: Mutex<ReplayCache>,
}

impl Auth {
    pub fn new(trusted: impl IntoIterator<Item = [u8; 32]>) -> Result<Self, String> {
        Self::with_replay_limits(trusted, MAX_SEEN_NONCES, (MAX_SEEN_NONCES / 4).max(1))
    }

    pub fn with_replay_cap(
        trusted: impl IntoIterator<Item = [u8; 32]>,
        max_seen: usize,
    ) -> Result<Self, String> {
        Self::with_replay_limits(trusted, max_seen, max_seen)
    }

    pub fn with_replay_limits(
        trusted: impl IntoIterator<Item = [u8; 32]>,
        max_seen: usize,
        max_per_key: usize,
    ) -> Result<Self, String> {
        let trusted: HashSet<[u8; 32]> = trusted.into_iter().collect();
        if trusted.is_empty() {
            return Err("no trusted keys: set CE_DIST_TRUSTED_KEYS or ~/.ce/dist-trusted-keys (run `ce-dist keygen`); refusing to serve unauthenticated".into());
        }
        Ok(Self {
            trusted,
            seen: Mutex::new(ReplayCache::new(max_seen, max_per_key)),
        })
    }

    pub fn trusted_len(&self) -> usize {
        self.trusted.len()
    }

    /// Trust set from `CE_DIST_TRUSTED_KEYS` (comma-separated hex) + `~/.ce/dist-trusted-keys` (one per line).
    pub fn from_env(extra: impl IntoIterator<Item = [u8; 32]>) -> Result<Self, String> {
        let mut keys: Vec<[u8; 32]> = extra.into_iter().collect();
        let mut add = |s: &str| {
            for tok in s.split(|c: char| c == ',' || c.is_whitespace()).filter(|t| !t.is_empty()) {
                if let Some(k) = from_hex_n::<32>(tok) {
                    keys.push(k);
                }
            }
        };
        if let Ok(v) = std::env::var("CE_DIST_TRUSTED_KEYS") {
            add(&v);
        }
        if let Some(Ok(v)) = home_file("dist-trusted-keys").map(std::fs::read_to_string) {
            add(&v);
        }
        Self::new(keys)
    }

    pub fn verify(&self, req: &HttpReq, now: u64) -> Result<[u8; 32], AuthErr> {
        let id = req.header("x-ce-id").ok_or(AuthErr::Missing)?;
        let ts = req.header("x-ce-ts").ok_or(AuthErr::Missing)?;
        let nonce = req.header("x-ce-nonce").ok_or(AuthErr::Missing)?;
        let sig = req.header("x-ce-sig").ok_or(AuthErr::Missing)?;
        let pk = from_hex_n::<32>(id).ok_or(AuthErr::Malformed)?;
        let sig = from_hex_n::<64>(sig).ok_or(AuthErr::Malformed)?;
        let ts: u64 = ts.parse().map_err(|_| AuthErr::Malformed)?;
        if nonce.len() < 16 || nonce.len() > 64 || !nonce.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(AuthErr::Malformed);
        }
        if !self.trusted.contains(&pk) {
            return Err(AuthErr::UntrustedKey);
        }
        if now.abs_diff(ts) > MAX_SKEW_SECS {
            return Err(AuthErr::Stale);
        }
        let vk = VerifyingKey::from_bytes(&pk).map_err(|_| AuthErr::Malformed)?;
        let msg = signing_message(&req.method, &req.path, ts, nonce, &req.body);
        vk.verify_strict(&msg, &Signature::from_bytes(&sig)).map_err(|_| AuthErr::BadSignature)?;
        // Bounded O(1)-amortized replay protection only after signature verification.
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        seen.check_and_insert(pk, nonce, ts, now)?;
        Ok(pk)
    }

    pub fn check(&self, req: &HttpReq) -> Result<[u8; 32], HttpErr> {
        self.verify(req, now_secs()).map_err(|e| match e {
            AuthErr::Missing => HttpErr(401, "missing ce-cap signature"),
            AuthErr::Malformed => HttpErr(401, "malformed ce-cap signature"),
            AuthErr::UntrustedKey => HttpErr(401, "untrusted key"),
            AuthErr::Stale => HttpErr(401, "stale timestamp"),
            AuthErr::Replay => HttpErr(401, "replayed request"),
            AuthErr::BadSignature => HttpErr(401, "bad signature"),
            AuthErr::RateLimited => HttpErr(429, "replay cache busy; retry later"),
        })
    }
}

// ── Finite / bounds validation ──────────────────────────────────────────────

pub fn finite_scale(scale: f32) -> Result<f32, HttpErr> {
    if scale.is_finite() && scale >= 0.0 && scale <= 1.0e12 {
        Ok(scale)
    } else {
        Err(HttpErr(400, "non-finite or out-of-range scale"))
    }
}

pub fn ensure_finite(v: &[f32]) -> Result<(), HttpErr> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(HttpErr(400, "NaN/Inf in tensor"))
    }
}

/// Little-endian reader over a byte slice that returns errors instead of panicking.
pub struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], HttpErr> {
        let end = self.pos.checked_add(n).ok_or(HttpErr(400, "length overflow"))?;
        let s = self.buf.get(self.pos..end).ok_or(HttpErr(400, "truncated frame"))?;
        self.pos = end;
        Ok(s)
    }
    pub fn u32(&mut self) -> Result<u32, HttpErr> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub fn f32(&mut self) -> Result<f32, HttpErr> {
        Ok(f32::from_bits(self.u32()?))
    }
    pub fn rest(&mut self) -> &'a [u8] {
        let s = &self.buf[self.pos..];
        self.pos = self.buf.len();
        s
    }
}

/// Parse and validate a pseudo-gradient push: `[hdr_len u32][json][scale f32][int8...]`.
#[derive(Debug)]
pub struct PushDelta<'a> {
    pub node: String,
    pub device: String,
    pub local_loss: f32,
    pub local_steps: usize,
    pub scale: f32,
    pub q: &'a [u8],
}

fn clean_label(s: &str, max: usize) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric() || "-_.:".contains(*c)).take(max).collect()
}

pub fn parse_push_delta(body: &[u8]) -> Result<PushDelta<'_>, HttpErr> {
    let mut c = Cursor::new(body);
    let hdr_len = c.u32()? as usize;
    if hdr_len > 4096 {
        return Err(HttpErr(400, "meta too large"));
    }
    let meta_bytes = c.take(hdr_len)?;
    let scale = finite_scale(c.f32()?)?;
    let q = c.rest();
    let meta: serde_json::Value =
        serde_json::from_slice(meta_bytes).map_err(|_| HttpErr(400, "bad meta json"))?;
    let node = clean_label(meta["node"].as_str().unwrap_or("peer"), 48);
    let device = clean_label(meta["device"].as_str().unwrap_or("unknown"), 48);
    let loss = meta["local_loss"].as_f64().unwrap_or(0.0) as f32;
    let local_loss = if loss.is_finite() { loss } else { 0.0 };
    let local_steps = (meta["local_steps"].as_u64().unwrap_or(1) as usize).clamp(1, 1_000_000);
    Ok(PushDelta { node: if node.is_empty() { "peer".into() } else { node }, device, local_loss, local_steps, scale, q })
}

pub struct Stage1Frame<'a> {
    pub b: usize,
    pub t: usize,
    pub d: usize,
    pub scale: f32,
    pub q: &'a [u8],
}

/// Parse `[b u32][t u32][d u32][scale f32][int8 b*t*d]` with checked arithmetic and an exact length match.
pub fn parse_stage1_frame(body: &[u8], expect_d: usize) -> Result<Stage1Frame<'_>, HttpErr> {
    let mut c = Cursor::new(body);
    let b = c.u32()? as usize;
    let t = c.u32()? as usize;
    let d = c.u32()? as usize;
    let scale = finite_scale(c.f32()?)?;
    if b == 0 || t == 0 || b > 64 || t > 8192 || d != expect_d {
        return Err(HttpErr(400, "bad shape"));
    }
    let n = b
        .checked_mul(t)
        .and_then(|x| x.checked_mul(d))
        .filter(|&n| n <= MAX_ACT_ELEMS)
        .ok_or(HttpErr(400, "shape overflow"))?;
    let q = c.rest();
    if q.len() != n {
        return Err(HttpErr(400, "payload length does not match shape"));
    }
    Ok(Stage1Frame { b, t, d, scale, q })
}

// ── CE-DISC-1: Signed Ed25519 UDP Multicast & Emergent Discovery ────────────

/// Canonical CE-DISC-1 LAN multicast group (`239.77.67.69`, ASCII `"MCE"`) and port (`47769`),
/// shared byte-for-byte with `cell.registry` v3 (`discovery.rs`).
pub const CE_DISC_MCAST_GROUP: Ipv4Addr = Ipv4Addr::new(239, 77, 67, 69);
pub const CE_DISC_MCAST_PORT: u16 = 47769;
pub const MAX_CE_DISC_DATAGRAM: usize = 8192;
pub const MAX_CE_DISC_SKEW_SECS: u64 = 300;
pub const MAX_CE_DISC_TTL_SECS: u64 = 7 * 86_400;

/// Normalize legacy `cell://` URI aliases silently to canonical `ce://`.
pub fn normalize_ce_uri(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("cell://") {
        format!("ce://{rest}")
    } else {
        trimmed.to_string()
    }
}

/// Signed Ed25519 capability advertisement (`CE-DISC-1` `ShardNodeCapability`),
/// wire-compatible byte-for-byte with `cell.registry` v3 `ShardNodeCapEnvelope`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ShardNodeCapability {
    pub node_id: String,
    #[serde(default)]
    pub node_name: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub cap: String,
    #[serde(default)]
    pub ce_uri: String,
    #[serde(default)]
    pub door_addr: String,
    #[serde(default)]
    pub org_tags: Vec<String>,
    #[serde(default)]
    pub ram_free_mb: u32,
    #[serde(default)]
    pub vram_free_mb: u32,
    #[serde(default)]
    pub load_pct: u8,
    #[serde(default)]
    pub rtt_ms: u16,
    #[serde(default)]
    pub region: String,
    #[serde(default)]
    pub meta_json: String,
    pub ts_unix: u64,
    pub ttl_s: u64,
    pub sig_hex: String,
}

impl ShardNodeCapability {
    pub fn effective_cap(&self) -> String {
        if !self.cap.is_empty() {
            self.cap.clone()
        } else if !self.model.is_empty() {
            format!("ai.llm.{}", self.model)
        } else {
            "compute.llm.shard".to_string()
        }
    }

    pub fn effective_ce_uri(&self) -> String {
        if !self.ce_uri.is_empty() {
            normalize_ce_uri(&self.ce_uri)
        } else if !self.model.is_empty() {
            format!("ce://llm/{}", self.model)
        } else {
            String::new()
        }
    }

    /// Matches `cell.registry` v3 `From<ShardNodeCapEnvelope> for CapAdvert` (`"lan"` default).
    pub fn effective_region(&self) -> String {
        let r = self.region.trim();
        if r.is_empty() { "lan".to_string() } else { r.to_string() }
    }

    /// Matches `cell.registry` v3 `From<ShardNodeCapEnvelope> for CapAdvert` (`"{}"` default).
    pub fn effective_meta_json(&self) -> String {
        let m = self.meta_json.trim();
        if m.is_empty() { "{}".to_string() } else { m.to_string() }
    }

    /// Canonical domain-separated signing payload matching `cell.registry` v3 `advert_sign_bytes`.
    pub fn advert_sign_bytes(&self) -> Vec<u8> {
        let cap = self.effective_cap();
        let uri = self.effective_ce_uri();
        let region = self.effective_region();
        let meta = self.effective_meta_json();
        let orgs = self.org_tags.join(",");
        format!(
            "ce-disc-1|advert|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.node_id.to_ascii_lowercase(),
            self.node_name,
            cap,
            uri,
            self.door_addr,
            orgs,
            self.ram_free_mb,
            self.vram_free_mb,
            self.load_pct,
            self.rtt_ms,
            region,
            meta,
            self.ts_unix,
            self.ttl_s
        )
        .into_bytes()
    }

    /// Populate canonical fields (including `region="lan"` & `meta_json="{}"`) and sign with Ed25519.
    pub fn sign(&mut self, sk: &SigningKey) {
        self.node_id = to_hex(sk.verifying_key().as_bytes());
        self.cap = self.effective_cap();
        self.ce_uri = self.effective_ce_uri();
        self.region = self.effective_region();
        self.meta_json = self.effective_meta_json();
        if self.ts_unix == 0 {
            self.ts_unix = now_secs();
        }
        if self.ttl_s == 0 {
            self.ttl_s = 60;
        }
        let sig = sk.sign(&self.advert_sign_bytes());
        self.sig_hex = to_hex(&sig.to_bytes());
    }

    /// Fail-closed Ed25519 + delimiter/address sanity + freshness + optional trust-set verification.
    pub fn verify(
        &self,
        trusted: Option<&HashSet<[u8; 32]>>,
        now: u64,
    ) -> Result<[u8; 32], AuthErr> {
        let eff_cap = self.effective_cap();
        let eff_uri = self.effective_ce_uri();
        let eff_region = self.effective_region();
        if eff_cap.is_empty()
            || self.ttl_s == 0
            || self.ttl_s > MAX_CE_DISC_TTL_SECS
            || self.meta_json.len() > 1024
            || self.org_tags.len() > 16
        {
            return Err(AuthErr::Malformed);
        }
        // Reject pipe delimiter injection across all signing-payload fields (matches cell.registry).
        let no_pipe = |s: &str| !s.contains('|') && !s.bytes().any(|b| b.is_ascii_control());
        if !no_pipe(&self.node_name)
            || !no_pipe(&eff_cap)
            || !no_pipe(&eff_uri)
            || !no_pipe(&self.door_addr)
            || !no_pipe(&eff_region)
            || self.org_tags.iter().any(|t| !no_pipe(t) || t.contains(','))
        {
            return Err(AuthErr::Malformed);
        }
        // Validate routable door_addr (reject empty, whitespace, unspecified 0.0.0.0/::, or port 0).
        let addr_s = self.door_addr.trim();
        if addr_s.is_empty() || addr_s != self.door_addr || addr_s.chars().any(char::is_whitespace) {
            return Err(AuthErr::Malformed);
        }
        let parsed_addr: SocketAddr = addr_s.parse().map_err(|_| AuthErr::Malformed)?;
        if parsed_addr.ip().is_unspecified() || parsed_addr.port() == 0 {
            return Err(AuthErr::Malformed);
        }
        if self.ts_unix > now.saturating_add(MAX_CE_DISC_SKEW_SECS) {
            return Err(AuthErr::Stale);
        }
        if now > self.ts_unix.saturating_add(self.ttl_s) {
            return Err(AuthErr::Stale);
        }
        let pk = from_hex_n::<32>(&self.node_id).ok_or(AuthErr::Malformed)?;
        let sig = from_hex_n::<64>(&self.sig_hex).ok_or(AuthErr::Malformed)?;
        if let Some(set) = trusted {
            if !set.contains(&pk) {
                return Err(AuthErr::UntrustedKey);
            }
        }
        let vk = VerifyingKey::from_bytes(&pk).map_err(|_| AuthErr::Malformed)?;
        vk.verify_strict(&self.advert_sign_bytes(), &Signature::from_bytes(&sig))
            .map_err(|_| AuthErr::BadSignature)?;
        Ok(pk)
    }
}

/// Wire mirror of `cell.registry` v3 `LanFrame` (`{"frame":"Advert","data":{...}}`).
#[derive(serde::Deserialize)]
#[serde(tag = "frame", content = "data")]
enum LanFrameEnvelope {
    Advert(ShardNodeCapability),
}

/// Decode either a `cell.registry` v3 `LanFrame::Advert` OR a raw `ShardNodeCapability` JSON datagram.
pub fn decode_lan_advert(datagram: &[u8]) -> Option<ShardNodeCapability> {
    if datagram.is_empty() || datagram.len() > MAX_CE_DISC_DATAGRAM {
        return None;
    }
    if let Ok(LanFrameEnvelope::Advert(adv)) = serde_json::from_slice::<LanFrameEnvelope>(datagram) {
        return Some(adv);
    }
    serde_json::from_slice::<ShardNodeCapability>(datagram).ok()
}

/// Resolve a routable advertise address for a bound listener (never advertises `0.0.0.0:<port>`).
pub fn resolve_advertise_addr(bound: SocketAddr, explicit_adv: &str) -> String {
    let explicit = explicit_adv.trim();
    if !explicit.is_empty() {
        return explicit.to_string();
    }
    if !bound.ip().is_unspecified() {
        return bound.to_string();
    }
    // Probe OS routing table for our primary LAN/mesh IPv4 (no packets transmitted for UDP connect).
    let detected_ip = UdpSocket::bind("0.0.0.0:0")
        .and_then(|s| {
            s.connect("192.0.2.1:80")?;
            s.local_addr()
        })
        .ok()
        .map(|a| a.ip())
        .filter(|ip| !ip.is_unspecified())
        .unwrap_or(std::net::IpAddr::V4(Ipv4Addr::LOCALHOST));
    SocketAddr::new(detected_ip, bound.port()).to_string()
}

/// Bind a reusable UDP socket (`SO_REUSEADDR` + `SO_REUSEPORT` on Unix) so co-located `cell.registry`
/// and `ce-dist` processes can both listen on `239.77.67.69:47769` without `EADDRINUSE`.
pub fn bind_reusable_udp(bind_addr: SocketAddrV4) -> std::io::Result<UdpSocket> {
    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd;
        // SAFETY: Standard POSIX socket/setsockopt/bind sequence with full error checking and fd cleanup.
        unsafe {
            let fd = libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0);
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let one: libc::c_int = 1;
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_REUSEADDR,
                (&one as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_REUSEPORT,
                (&one as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            let sa = libc::sockaddr_in {
                sin_family: libc::AF_INET as libc::sa_family_t,
                sin_port: bind_addr.port().to_be(),
                sin_addr: libc::in_addr {
                    s_addr: u32::from_ne_bytes(bind_addr.ip().octets()),
                },
                sin_zero: [0; 8],
            };
            if libc::bind(
                fd,
                (&sa as *const libc::sockaddr_in).cast(),
                std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
            ) < 0
            {
                let err = std::io::Error::last_os_error();
                libc::close(fd);
                return Err(err);
            }
            Ok(UdpSocket::from_raw_fd(fd))
        }
    }
    #[cfg(not(unix))]
    {
        UdpSocket::bind(bind_addr)
    }
}

/// Broadcast a signed `ShardNodeCapability` to a UDP destination (with optional broadcast fallback).
pub fn broadcast_capability_to(
    advert: &ShardNodeCapability,
    dest: SocketAddrV4,
) -> Result<(), String> {
    let payload = serde_json::to_vec(advert).map_err(|e| e.to_string())?;
    if payload.len() > MAX_CE_DISC_DATAGRAM {
        return Err("CE-DISC-1 advert exceeds MAX_CE_DISC_DATAGRAM".into());
    }
    let sock = UdpSocket::bind("0.0.0.0:0").map_err(|e| e.to_string())?;
    let _ = sock.set_multicast_loop_v4(true);
    let _ = sock.set_multicast_ttl_v4(2);
    if sock.send_to(&payload, dest).is_ok() {
        return Ok(());
    }
    let _ = sock.set_broadcast(true);
    sock.send_to(&payload, SocketAddrV4::new(Ipv4Addr::BROADCAST, dest.port()))
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Broadcast a signed `ShardNodeCapability` onto canonical CE-DISC-1 multicast `239.77.67.69:47769`.
pub fn broadcast_capability(advert: &ShardNodeCapability) -> Result<(), String> {
    broadcast_capability_to(advert, SocketAddrV4::new(CE_DISC_MCAST_GROUP, CE_DISC_MCAST_PORT))
}

/// Listen briefly on an already-bound UDP socket for signed CE-DISC-1 adverts (`LanFrame::Advert` or `ShardNodeCapability`).
/// Fail-closed: drops unsigned, tampered, stale, or untrusted packets.
pub fn discover_lan_capabilities_on_sock(
    sock: UdpSocket,
    join_multicast: bool,
    cap_filter: Option<&str>,
    timeout: Duration,
    trusted: Option<&HashSet<[u8; 32]>>,
) -> Vec<ShardNodeCapability> {
    if join_multicast {
        let _ = sock.join_multicast_v4(&CE_DISC_MCAST_GROUP, &Ipv4Addr::UNSPECIFIED);
    }
    let _ = sock.set_read_timeout(Some(Duration::from_millis(50)));
    let deadline = Instant::now() + timeout;
    let mut best: HashMap<([u8; 32], String), ShardNodeCapability> = HashMap::new();
    let mut buf = [0u8; MAX_CE_DISC_DATAGRAM + 1];

    while Instant::now() < deadline && best.len() < 256 {
        let Ok((n, _src)) = sock.recv_from(&mut buf) else {
            continue;
        };
        let Some(mut adv) = decode_lan_advert(&buf[..n]) else {
            continue;
        };
        let now = now_secs();
        let Ok(pk) = adv.verify(trusted, now) else {
            continue;
        };
        adv.ce_uri = adv.effective_ce_uri();
        let eff_cap = adv.effective_cap();
        if let Some(f) = cap_filter {
            if eff_cap != f && !eff_cap.starts_with(f) && !adv.ce_uri.contains(f) {
                continue;
            }
        }
        let key = (pk, eff_cap);
        match best.get(&key) {
            Some(prev) if prev.ts_unix >= adv.ts_unix => {}
            _ => {
                best.insert(key, adv);
            }
        }
    }
    best.into_values().collect()
}

/// Bind reusable UDP socket and listen briefly for signed CE-DISC-1 adverts.
pub fn discover_lan_capabilities_on(
    bind_addr: SocketAddrV4,
    join_multicast: bool,
    cap_filter: Option<&str>,
    timeout: Duration,
    trusted: Option<&HashSet<[u8; 32]>>,
) -> Vec<ShardNodeCapability> {
    let Ok(sock) = bind_reusable_udp(bind_addr) else {
        return Vec::new();
    };
    discover_lan_capabilities_on_sock(sock, join_multicast, cap_filter, timeout, trusted)
}

/// Extract fail-closed Ed25519-verified endpoints from `cell.registry FindCap` JSON response.
/// Only adverts signed by a key in `trusted` with a valid routable `door_addr` are accepted.
pub fn parse_registry_find_cap(
    json_str: &str,
    trusted: &HashSet<[u8; 32]>,
    now: u64,
) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) else {
        return Vec::new();
    };
    let arr = v
        .as_array()
        .or_else(|| v["matches"].as_array())
        .or_else(|| v["items"].as_array());
    let mut out = Vec::new();
    for item in arr.into_iter().flatten() {
        let adv_val = if item.get("advert").is_some() { &item["advert"] } else { item };
        let Ok(adv) = serde_json::from_value::<ShardNodeCapability>(adv_val.clone()) else {
            continue;
        };
        if adv.verify(Some(trusted), now).is_err() {
            continue;
        }
        let ep = adv.door_addr.trim().to_string();
        if !ep.is_empty() && !out.contains(&ep) {
            out.push(ep);
        }
    }
    out
}

/// Discover live approved peer endpoints from `ce-scale status` JSON:
/// - If `capability` is provided, first checks `serves[]` for matching `allowed_caps` / `name` (zero hardcoded ports!).
/// - If `port` is `Some(p)` (`p > 0`, caller-supplied, never hardcoded), also builds `ip:p` from online approved peers.
/// - If `port` is `None`, extracts emergent peer URIs (`ce://llm/<name>`) or `pqc_endpoint` from `ce-scale status`.
pub fn parse_scale_peers(status_json: &str, port: Option<u16>, exclude_name: Option<&str>) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(status_json) else {
        return Vec::new();
    };
    let mut out: Vec<String> = Vec::new();
    for p in v["peers"].as_array().into_iter().flatten() {
        if p["online"].as_bool() != Some(true) || p["approved"].as_bool() == Some(false) {
            continue;
        }
        if exclude_name.is_some_and(|n| p["name"].as_str() == Some(n)) {
            continue;
        }
        if let Some(port_num) = port.filter(|&n| n > 0) {
            for key in ["real_ip", "cgnat_ip"] {
                if let Some(ip) = p[key].as_str().and_then(|s| s.parse::<std::net::Ipv4Addr>().ok()) {
                    let ep = format!("{ip}:{port_num}");
                    if !out.contains(&ep) {
                        out.push(ep);
                    }
                }
            }
        } else if let Some(ep) = p["pqc_endpoint"].as_str().filter(|s| !s.is_empty()) {
            if !out.contains(&ep.to_string()) {
                out.push(ep.to_string());
            }
        } else if let Some(name) = p["name"].as_str().filter(|s| !s.is_empty()) {
            let uri = format!("ce://llm/{name}");
            if !out.contains(&uri) {
                out.push(uri);
            }
        }
    }
    out
}

/// Extract advertised service endpoints matching `capability` from `ce-scale status` `serves[]` (zero hardcoded ports!).
pub fn parse_scale_capability_serves(status_json: &str, capability: &str) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(status_json) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for s in v["serves"].as_array().into_iter().flatten() {
        if s["enabled"].as_bool() == Some(false) {
            continue;
        }
        let name_match = s["name"].as_str().is_some_and(|n| n.contains(capability));
        let cap_match = s["allowed_caps"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|c| c.as_str().is_some_and(|cs| cs == capability || cs.starts_with(capability)));
        if name_match || cap_match {
            if let Some(ep) = s["listen"].as_str().or_else(|| s["target"].as_str()) {
                if !ep.is_empty() && !out.contains(&ep.to_string()) {
                    out.push(ep.to_string());
                }
            }
        }
    }
    out
}

/// Emergent CE-DISC-1 peer discovery (zero hardcoded ports or IPs, fail-closed Ed25519):
/// 1. Signed Ed25519 UDP multicast `ShardNodeCapability`/`LanFrame::Advert` (`239.77.67.69:47769`)
/// 2. `cell.registry` v3 `FindCap` (persisted mesh/village capability index, verified against trusted keys)
/// 3. `ce-scale status` `serves[]` & emergent peer fallback
pub fn discover_peers(port: Option<u16>, capability: Option<&str>) -> Vec<String> {
    let mut eps: Vec<String> = Vec::new();
    // Fail-closed: only accept LAN UDP or registry adverts when a local trust root set is configured.
    if let Ok(auth) = Auth::from_env([]) {
        let trusted_keys = &auth.trusted;

        // 1. CE-DISC-1 LAN UDP multicast signed adverts
        let lan_adverts = discover_lan_capabilities_on(
            SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, CE_DISC_MCAST_PORT),
            true,
            capability,
            Duration::from_millis(120),
            Some(trusted_keys),
        );
        for adv in lan_adverts {
            let ep = adv.door_addr.trim().to_string();
            if !ep.is_empty() && !eps.contains(&ep) {
                eps.push(ep);
            }
        }

        // 2. cell.registry v3 FindCap (all 7 FindCapReq fields; fail-closed signature + trust verification)
        if let Some(cap) = capability {
            let req = serde_json::json!({
                "cap": cap,
                "ce_uri": "",
                "org": "",
                "min_ram_mb": 0,
                "min_vram_mb": 0,
                "region": "",
                "limit": 32
            })
            .to_string();
            if let Ok(o) = std::process::Command::new("ce")
                .args(["cell", "call", "cell.registry", "FindCap", &req])
                .output()
            {
                if o.status.success() {
                    let now = now_secs();
                    for ep in parse_registry_find_cap(&String::from_utf8_lossy(&o.stdout), trusted_keys, now) {
                        if !eps.contains(&ep) {
                            eps.push(ep);
                        }
                    }
                }
            }
        }
    }

    // 3. ce-scale mesh fallback
    if let Ok(o) = std::process::Command::new("ce-scale").arg("status").output() {
        if o.status.success() {
            let json = String::from_utf8_lossy(&o.stdout);
            if let Some(cap) = capability {
                for ep in parse_scale_capability_serves(&json, cap) {
                    if !eps.contains(&ep) {
                        eps.push(ep);
                    }
                }
            }
            for ep in parse_scale_peers(&json, port, None) {
                if !eps.contains(&ep) {
                    eps.push(ep);
                }
            }
        }
    }
    eps
}

/// Try `explicit` endpoints first, then discovered ones, until `call` succeeds. Returns the winning endpoint.
pub fn failover<T>(
    candidates: &[String],
    mut call: impl FnMut(&str) -> Result<T, String>,
) -> Result<(String, T), String> {
    let mut errors = Vec::new();
    for ep in candidates {
        match call(ep) {
            Ok(v) => return Ok((ep.clone(), v)),
            Err(e) => errors.push(format!("{ep}: {e}")),
        }
    }
    Err(format!("all {} stage1 peers failed [{}]", candidates.len(), errors.join("; ")))
}

// ── Server connection driver ────────────────────────────────────────────────

pub type Routed = Result<(&'static str, Vec<u8>), HttpErr>;

/// Read one request (bounded, with timeouts), authenticate it, pass the verified Ed25519 pubkey
/// to `handler` under `catch_unwind`, and always answer with a well-formed response.
pub fn serve_conn<F>(stream: TcpStream, auth: &Auth, handler: F)
where
    F: FnOnce(&HttpReq, [u8; 32]) -> Routed,
{
    let _ = stream.set_read_timeout(Some(SERVER_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(SERVER_IO_TIMEOUT));
    let Ok(rd) = stream.try_clone() else { return };
    let mut out = stream;
    let mut reader = std::io::BufReader::new(rd);
    let result: Routed = match read_request(&mut reader, MAX_BODY_BYTES) {
        Err(e) => Err(e),
        Ok(req) => {
            if req.method == "OPTIONS" {
                Err(HttpErr(405, "no cross-origin access"))
            } else {
                auth.check(&req).and_then(|verified_pk| {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        handler(&req, verified_pk)
                    }))
                    .unwrap_or(Err(HttpErr(500, "internal error")))
                })
            }
        }
    };
    let _ = match result {
        Ok((ctype, body)) => write_response(&mut out, "200 OK", ctype, &body),
        Err(e) => write_response(&mut out, &e.status_line(), "text/plain", e.1.as_bytes()),
    };
}

// ── Client call (signed, bounded, status-checked) ───────────────────────────

pub fn signed_call(
    sk: &SigningKey,
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    connect_timeout: Duration,
) -> Result<Vec<u8>, String> {
    let clean = addr.trim_start_matches("http://").trim_start_matches("https://").trim_end_matches('/');
    let sock = clean
        .to_socket_addrs()
        .map_err(|e| e.to_string())?
        .next()
        .ok_or("no address")?;
    let mut stream = TcpStream::connect_timeout(&sock, connect_timeout).map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(Duration::from_secs(120))).map_err(|e| e.to_string())?;
    stream.set_write_timeout(Some(Duration::from_secs(60))).map_err(|e| e.to_string())?;
    let payload = body.unwrap_or(&[]);
    let mut hdr = format!(
        "{method} {path} HTTP/1.1\r\nHost: {clean}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n",
        payload.len()
    );
    for (k, v) in sign_request(sk, method, path, payload) {
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("\r\n");
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(payload).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    stream
        .take(MAX_RESPONSE_BYTES as u64 + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() > MAX_RESPONSE_BYTES {
        return Err("response too large".into());
    }
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or("malformed response")?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let status = head.lines().next().unwrap_or("");
    if status.split_whitespace().nth(1) != Some("200") {
        return Err(format!("peer replied `{status}`"));
    }
    Ok(raw[split + 4..].to_vec())
}

#[cfg(test)]
mod tests;
