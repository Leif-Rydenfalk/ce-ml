use super::*;
use crate::{
    alice_model_config, handle_coordinator_req, handle_stage1_req, quantize_int8, CoordinatorState,
};
use ce_nn::{Module, TransformerLM, VarMap};
use ce_tensor::{Device, Shape};
use std::collections::BTreeMap;
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn test_key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

fn raw_http_exchange(addr: std::net::SocketAddr, raw_req: &[u8]) -> String {
    let mut s = TcpStream::connect(addr).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    s.write_all(raw_req).expect("write");
    s.flush().ok();
    let mut resp = Vec::new();
    let _ = s.read_to_end(&mut resp);
    String::from_utf8_lossy(&resp).into_owned()
}

fn build_raw_signed_http(
    sk: &SigningKey,
    method: &str,
    path: &str,
    body: &[u8],
    ts: u64,
    nonce: &str,
) -> Vec<u8> {
    let mut out = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in sign_request_with(sk, method, path, body, ts, nonce) {
        out.push_str(&format!("{k}: {v}\r\n"));
    }
    out.push_str("\r\n");
    let mut bytes = out.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

fn make_stage1_payload(b: u32, t: u32, d: u32, scale: f32, q: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(16 + q.len());
    p.extend_from_slice(&b.to_le_bytes());
    p.extend_from_slice(&t.to_le_bytes());
    p.extend_from_slice(&d.to_le_bytes());
    p.extend_from_slice(&scale.to_le_bytes());
    p.extend_from_slice(q);
    p
}

// ── RT-21 P0 #1: Ed25519 ce-cap Auth + No Wildcard CORS ─────────────────────

#[test]
fn rt21_p0_1_fail_closed_auth_and_no_wildcard_cors() {
    // Empty trust set MUST refuse to start (fail closed).
    assert!(Auth::new(std::iter::empty()).is_err());

    let trusted_sk = test_key(0x11);
    let untrusted_sk = test_key(0x22);
    let auth = Arc::new(Auth::new([*trusted_sk.verifying_key().as_bytes()]).unwrap());

    let state = Arc::new(Mutex::new(CoordinatorState {
        d_model: 32,
        n_layers: 1,
        weights: vec![0.1, 0.2, 0.3, 0.4],
        outer_vel: vec![0.0; 4],
        global_round: 0,
        outer_lr: 0.5,
        outer_beta: 0.9,
        peers: BTreeMap::new(),
        total_wan_bytes: 0,
        equivalent_ddp_bytes: 0,
        pending_deltas: BTreeMap::new(),
        quorum: 1,
    }));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st_bg = Arc::clone(&state);
    let auth_bg = Arc::clone(&auth);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten().take(7) {
            serve_conn(stream, &auth_bg, |req, pk| handle_coordinator_req(req, pk, &st_bg));
        }
    });

    // 1. Unauthenticated GET -> 401 + NO CORS header
    let r1 = raw_http_exchange(addr, b"GET /api/alice/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r1.starts_with("HTTP/1.1 401"), "expected 401, got: {r1}");
    assert!(!r1.to_ascii_lowercase().contains("access-control-allow-origin"));

    // 2. CORS preflight OPTIONS -> 405 + NO CORS header
    let r2 = raw_http_exchange(addr, b"OPTIONS /api/alice/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r2.starts_with("HTTP/1.1 405"), "expected 405, got: {r2}");
    assert!(!r2.to_ascii_lowercase().contains("access-control-allow-origin"));

    // 3. Untrusted Ed25519 key -> 401
    let now = now_secs();
    let r3 = raw_http_exchange(
        addr,
        &build_raw_signed_http(&untrusted_sk, "GET", "/api/alice/status", b"", now, "0011223344556677"),
    );
    assert!(r3.starts_with("HTTP/1.1 401"), "expected 401 for untrusted key, got: {r3}");

    // 4. Stale timestamp -> 401
    let r4 = raw_http_exchange(
        addr,
        &build_raw_signed_http(&trusted_sk, "GET", "/api/alice/status", b"", now.saturating_sub(300), "1111223344556677"),
    );
    assert!(r4.starts_with("HTTP/1.1 401"), "expected 401 for stale ts, got: {r4}");

    // 5. Valid signed request -> 200 OK and STILL zero wildcard CORS header
    let good_req = build_raw_signed_http(&trusted_sk, "GET", "/api/alice/status", b"", now, "aabbccddeeff0011");
    let r5 = raw_http_exchange(addr, &good_req);
    assert!(r5.starts_with("HTTP/1.1 200"), "expected 200, got: {r5}");
    assert!(!r5.to_ascii_lowercase().contains("access-control-allow-origin"));

    // 6. Replay exact same signed request -> 401
    let r6 = raw_http_exchange(addr, &good_req);
    assert!(r6.starts_with("HTTP/1.1 401"), "expected 401 on replay, got: {r6}");

    // 7. Tampered body after valid signature -> 401
    let mut tampered = build_raw_signed_http(&trusted_sk, "POST", "/api/alice/push_delta", b"aaaa", now, "ffeeddccbbaa9988");
    let len = tampered.len();
    tampered[len - 1] = b'b';
    let r7 = raw_http_exchange(addr, &tampered);
    assert!(r7.starts_with("HTTP/1.1 401"), "expected 401 on tampered body, got: {r7}");
}

// ── RT-21 P0 #2: Finite (No NaN/Inf) Tensor Validation ──────────────────────

#[test]
fn rt21_p0_2_rejects_nan_and_inf_tensors_and_scales() {
    // Local quantizer rejects NaN and Inf instead of silently swallowing them.
    assert!(quantize_int8(&[1.0, f32::NAN, 0.5]).is_err());
    assert!(quantize_int8(&[1.0, f32::INFINITY]).is_err());
    assert!(quantize_int8(&[f32::NEG_INFINITY, 0.0]).is_err());
    assert!(quantize_int8(&[0.5, -0.25, 0.0]).is_ok());

    let sk = test_key(0x33);
    let auth = Arc::new(Auth::new([*sk.verifying_key().as_bytes()]).unwrap());
    let state = Arc::new(Mutex::new(CoordinatorState {
        d_model: 32,
        n_layers: 1,
        weights: vec![1.0, 2.0, 3.0, 4.0],
        outer_vel: vec![0.0; 4],
        global_round: 0,
        outer_lr: 0.5,
        outer_beta: 0.9,
        peers: BTreeMap::new(),
        total_wan_bytes: 0,
        equivalent_ddp_bytes: 0,
        pending_deltas: BTreeMap::new(),
        quorum: 1,
    }));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st_bg = Arc::clone(&state);
    let auth_bg = Arc::clone(&auth);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten().take(4) {
            serve_conn(stream, &auth_bg, |req, pk| handle_coordinator_req(req, pk, &st_bg));
        }
    });

    let meta = br#"{"node":"evil","device":"gpu","local_steps":1,"local_loss":0.5}"#;
    let now = now_secs();
    for (idx, bad_scale) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5f32].iter().enumerate() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        payload.extend_from_slice(meta);
        payload.extend_from_slice(&bad_scale.to_le_bytes());
        payload.extend_from_slice(&[1u8, 2, 3, 4]);
        let req = build_raw_signed_http(
            &sk,
            "POST",
            "/api/alice/push_delta",
            &payload,
            now,
            &format!("deadbeef0000000{idx}"),
        );
        let resp = raw_http_exchange(addr, &req);
        assert!(resp.starts_with("HTTP/1.1 400"), "scale {bad_scale} must be 400, got: {resp}");
    }

    // Coordinator state must remain uncorrupted and 100% finite.
    let g = state.lock().unwrap();
    assert_eq!(g.global_round, 0);
    assert_eq!(g.weights, vec![1.0, 2.0, 3.0, 4.0]);
}

// ── RT-21 P0 #3: MAX_BODY_BYTES, Underflow/Slice Bounds, Zero Server Panic ──

#[test]
fn rt21_p0_3_bounds_underflow_and_zero_server_panic() {
    // 1. Oversized Content-Length rejected with 413 without OOM allocation.
    let raw = b"POST /api/alice/stage1 HTTP/1.1\r\nContent-Length: 9999999999\r\n\r\n";
    let mut rd = BufReader::new(&raw[..]);
    assert_eq!(read_request(&mut rd, MAX_BODY_BYTES).unwrap_err().0, 413);

    // 2. Spin up a real Stage 1 server and attack it with underflow (t=0), overflow (b=u32::MAX),
    //    truncated frames, NaN scale, and mismatched dims, then verify it STILL serves a valid request!
    let sk = test_key(0x44);
    let auth = Arc::new(Auth::new([*sk.verifying_key().as_bytes()]).unwrap());
    let d_model = 32usize;
    let n_layers = 2usize;
    let split = 1usize;
    let cfg = alice_model_config(64, d_model, n_layers);
    let vm = VarMap::with_seed(Device::Cpu, 99);
    let model = Arc::new(TransformerLM::new(cfg, vm.builder()).unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let m_bg = Arc::clone(&model);
    let auth_bg = Arc::clone(&auth);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten().take(6) {
            serve_conn(stream, &auth_bg, |req, _pk| {
                handle_stage1_req(req, &m_bg, split, n_layers, d_model, &Device::Cpu)
            });
        }
    });

    let now = now_secs();
    // Attack A: t = 0 (previously caused `t - 1` underflow panic + crashed stage1 server!)
    let p_t0 = make_stage1_payload(1, 0, d_model as u32, 0.01, &[]);
    let r_a = raw_http_exchange(addr, &build_raw_signed_http(&sk, "POST", "/api/alice/stage1", &p_t0, now, "aa00000000000001"));
    assert!(r_a.starts_with("HTTP/1.1 400"), "t=0 must return 400, got: {r_a}");

    // Attack B: b * t * d integer overflow
    let p_ovf = make_stage1_payload(u32::MAX, u32::MAX, d_model as u32, 0.01, &[1, 2, 3]);
    let r_b = raw_http_exchange(addr, &build_raw_signed_http(&sk, "POST", "/api/alice/stage1", &p_ovf, now, "aa00000000000002"));
    assert!(r_b.starts_with("HTTP/1.1 400"), "overflow must return 400, got: {r_b}");

    // Attack C: truncated short body (< 16 bytes)
    let r_c = raw_http_exchange(addr, &build_raw_signed_http(&sk, "POST", "/api/alice/stage1", &[1, 2, 3], now, "aa00000000000003"));
    assert!(r_c.starts_with("HTTP/1.1 400"), "short frame must return 400, got: {r_c}");

    // Attack D: NaN scale in stage1 activation
    let p_nan = make_stage1_payload(1, 2, d_model as u32, f32::NAN, &vec![1u8; 2 * d_model]);
    let r_d = raw_http_exchange(addr, &build_raw_signed_http(&sk, "POST", "/api/alice/stage1", &p_nan, now, "aa00000000000004"));
    assert!(r_d.starts_with("HTTP/1.1 400"), "NaN scale must return 400, got: {r_d}");

    // Attack E: malformed push_delta hdr_len = u32::MAX overflow check
    let mut bad_push = Vec::new();
    bad_push.extend_from_slice(&u32::MAX.to_le_bytes());
    bad_push.extend_from_slice(b"junk");
    assert_eq!(parse_push_delta(&bad_push).unwrap_err().0, 400);

    // Oversized Content-Length over real socket -> 413, server stays alive!
    let r_e = raw_http_exchange(
        addr,
        b"POST /api/alice/stage1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999999\r\n\r\n",
    );
    assert!(r_e.starts_with("HTTP/1.1 413"), "oversized body must return 413, got: {r_e}");

    // Recovery proof: valid signed request STILL succeeds with 200 OK after all attacks!
    let p_ok = make_stage1_payload(1, 2, d_model as u32, 0.01, &vec![5u8; 2 * d_model]);
    let r_ok = raw_http_exchange(addr, &build_raw_signed_http(&sk, "POST", "/api/alice/stage1", &p_ok, now, "aa00000000000005"));
    assert!(r_ok.starts_with("HTTP/1.1 200"), "server must survive and return 200, got: {r_ok}");
}

// ── RT-21 P0 #4: Multi-Peer Stage1 Failover over Emergent ce-scale Discovery ─

#[test]
fn rt21_p0_4_emergent_discovery_and_stage1_failover() {
    // 1. Parse emergent ce-scale status JSON (online+approved only, offline/unapproved filtered).
    let ip = |last: u8| std::net::Ipv4Addr::new(192, 0, 2, last).to_string();
    let sample_status = format!(
        r#"{{
        "ok": true,
        "peers": [
            {{"name": "dead-peer", "real_ip": "{}", "online": false, "approved": true}},
            {{"name": "rogue-peer", "real_ip": "{}", "online": true, "approved": false}},
            {{"name": "gpu-node-a", "real_ip": "{}", "cgnat_ip": "{}", "online": true, "approved": true}},
            {{"name": "gpu-node-b", "real_ip": "{}", "cgnat_ip": "{}", "online": true, "approved": true}}
        ]
    }}"#,
        ip(10), ip(11), ip(12), ip(12), ip(13), ip(14)
    );
    let eps = parse_scale_peers(&sample_status, Some(9001), None);
    assert_eq!(
        eps,
        vec![
            format!("{}:9001", ip(12)),
            format!("{}:9001", ip(13)),
            format!("{}:9001", ip(14)),
        ]
    );

    // 2. Real 3-peer failover test:
    //    - Peer 1: closed port (connection refused)
    //    - Peer 2: returns HTTP 503 Service Unavailable
    //    - Peer 3: healthy authenticated stage1 server -> MUST win!
    let dead_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_addr = dead_listener.local_addr().unwrap().to_string();
    drop(dead_listener); // closed port

    let bad_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let bad_addr = bad_listener.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        if let Ok((mut s, _)) = bad_listener.accept() {
            let mut tmp = [0u8; 512];
            let _ = s.read(&mut tmp);
            let _ = write_response(&mut s, "503 Service Unavailable", "text/plain", b"overloaded");
        }
    });

    let sk = test_key(0x55);
    let auth = Arc::new(Auth::new([*sk.verifying_key().as_bytes()]).unwrap());
    let d_model = 32usize;
    let n_layers = 2usize;
    let split = 1usize;
    let cfg = alice_model_config(64, d_model, n_layers);
    let vm = VarMap::with_seed(Device::Cpu, 99);
    let model = Arc::new(TransformerLM::new(cfg, vm.builder()).unwrap());

    let good_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let good_addr = good_listener.local_addr().unwrap().to_string();
    let m_bg = Arc::clone(&model);
    let auth_bg = Arc::clone(&auth);
    std::thread::spawn(move || {
        if let Ok((stream, _)) = good_listener.accept() {
            serve_conn(stream, &auth_bg, |req, _pk| {
                handle_stage1_req(req, &m_bg, split, n_layers, d_model, &Device::Cpu)
            });
        }
    });

    // Build real stage0 activation payload
    let tokens = vec![1u32, 2, 3, 4];
    let h = ce_tensor::no_grad(|| {
        let mut h = model.tok_emb.forward_ids(&tokens, Shape::new(vec![1, 4]))?;
        for blk in &model.blocks[..split] {
            h = blk.forward(h)?;
        }
        h.to_vec()
    })
    .unwrap();
    let (scale, q) = quantize_int8(&h).unwrap();
    let payload = make_stage1_payload(1, 4, d_model as u32, scale, &q);

    let candidates = vec![dead_addr, bad_addr, good_addr.clone()];
    let (winner, resp_raw) = failover(&candidates, |ep| {
        signed_call(&sk, ep, "POST", "/api/alice/stage1", Some(&payload), Duration::from_secs(2))
    })
    .expect("failover must succeed on healthy peer 3");
    assert_eq!(winner, good_addr);
    let resp: serde_json::Value = serde_json::from_slice(&resp_raw).unwrap();
    assert!(resp["top_token_id"].as_u64().is_some());
}

#[test]
fn emergent_qwen4_cluster_sharding_uses_zero_hardcoded_endpoints() {
    let cfg = ce_nn::Qwen4MoeConfig::qwen4_35b_a3b();
    let ip = |last: u8| std::net::Ipv4Addr::new(192, 0, 2, last).to_string();
    let sample_status = format!(
        r#"{{
        "ok": true,
        "peers": [
            {{"name": "node-a", "real_ip": "{}", "online": true, "approved": true}},
            {{"name": "node-b", "real_ip": "{}", "online": true, "approved": true}},
            {{"name": "offline-node", "real_ip": "{}", "online": false, "approved": true}}
        ]
    }}"#,
        ip(10), ip(20), ip(30)
    );
    let peers = parse_scale_peers(&sample_status, None, None);
    assert_eq!(peers, vec!["ce://llm/node-a", "ce://llm/node-b"]);
    let plan = crate::qwen4_cluster::plan_emergent_shards(&cfg, &peers);
    assert_eq!(plan.len(), 3); // local + 2 online approved peers
    assert_eq!(plan.first().unwrap().start_layer, 0);
    assert_eq!(plan.last().unwrap().end_layer, cfg.n_layers);
    let total_l: usize = plan.iter().map(|s| s.n_layers).sum();
    assert_eq!(total_l, cfg.n_layers);
    for s in &plan {
        assert_eq!(s.int8_hop_bytes, 16 + cfg.d_model);
    }
}

// ── RT-31 Wave-4 P0 Regressions: Quorum Bypass, Replay Cache DoS, Zero Hardcoded Ports ──

#[test]
fn rt31_single_key_cannot_bypass_quorum_or_spoof_peers() {
    let sk1 = test_key(0x61);
    let sk2 = test_key(0x62);
    let auth = Arc::new(
        Auth::new([
            *sk1.verifying_key().as_bytes(),
            *sk2.verifying_key().as_bytes(),
        ])
        .unwrap(),
    );
    let state = Arc::new(Mutex::new(CoordinatorState {
        d_model: 32,
        n_layers: 1,
        weights: vec![1.0, 2.0, 3.0, 4.0],
        outer_vel: vec![0.0; 4],
        global_round: 0,
        outer_lr: 0.5,
        outer_beta: 0.9,
        peers: BTreeMap::new(),
        total_wan_bytes: 0,
        equivalent_ddp_bytes: 0,
        pending_deltas: BTreeMap::new(),
        quorum: 2,
    }));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st_bg = Arc::clone(&state);
    let auth_bg = Arc::clone(&auth);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten().take(3) {
            serve_conn(stream, &auth_bg, |req, pk| handle_coordinator_req(req, pk, &st_bg));
        }
    });

    let make_delta = |spoof_name: &str| {
        let meta = format!(r#"{{"node":"{spoof_name}","device":"cpu","local_steps":1,"local_loss":0.2}}"#);
        let mut p = Vec::new();
        p.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        p.extend_from_slice(meta.as_bytes());
        p.extend_from_slice(&0.01f32.to_le_bytes());
        p.extend_from_slice(&[1u8, 2, 3, 4]);
        p
    };

    let now = now_secs();
    // 1. Key 1 submits once with spoofed node name -> 200 OK, pending=1, round still 0
    let r1 = raw_http_exchange(
        addr,
        &build_raw_signed_http(&sk1, "POST", "/api/alice/push_delta", &make_delta("spoof-1"), now, "bb00000000000001"),
    );
    assert!(r1.starts_with("HTTP/1.1 200"), "1st push must succeed: {r1}");

    // 2. Key 1 tries to bypass quorum=2 with a different spoofed node name -> MUST be 409 Conflict!
    let r2 = raw_http_exchange(
        addr,
        &build_raw_signed_http(&sk1, "POST", "/api/alice/push_delta", &make_delta("spoof-2"), now, "bb00000000000002"),
    );
    assert!(r2.starts_with("HTTP/1.1 409"), "duplicate key in round must be 409: {r2}");
    {
        let g = state.lock().unwrap();
        assert_eq!(g.global_round, 0, "single key must NOT advance quorum=2 round");
        assert_eq!(g.peers.len(), 1, "spoofed node names must NOT grow peers map");
        let pinfo = g.peers.values().next().unwrap();
        assert!(pinfo.node.starts_with("ed25519:"), "peer id must be authenticated key fingerprint, got {}", pinfo.node);
    }

    // 3. Distinct Key 2 submits -> quorum=2 reached legitimately, round advances to 1!
    let r3 = raw_http_exchange(
        addr,
        &build_raw_signed_http(&sk2, "POST", "/api/alice/push_delta", &make_delta("worker-2"), now, "bb00000000000003"),
    );
    assert!(r3.starts_with("HTTP/1.1 200"), "2nd distinct key must succeed: {r3}");
    let g = state.lock().unwrap();
    assert_eq!(g.global_round, 1);
    assert_eq!(g.peers.len(), 2);
}

#[test]
fn rt31_auth_seen_cache_is_bounded_and_expires_in_o1() {
    let sk = test_key(0x77);
    let auth = Auth::with_replay_cap([*sk.verifying_key().as_bytes()], 4).unwrap();
    let base_now = 1_800_000_000u64;

    let make_req = |ts: u64, nonce: &str| {
        let headers: Vec<(String, String)> = sign_request_with(&sk, "GET", "/api/alice/status", b"", ts, nonce)
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        HttpReq {
            method: "GET".into(),
            path: "/api/alice/status".into(),
            headers,
            body: Vec::new(),
        }
    };

    for i in 0..4u64 {
        let req = make_req(base_now, &format!("cc0000000000000{i}"));
        assert!(auth.verify(&req, base_now).is_ok());
    }
    // 5th unique nonce within the same window hits hard cap -> RateLimited (429), no unbounded growth!
    let req_cap = make_req(base_now, "cc00000000000009");
    assert_eq!(auth.verify(&req_cap, base_now), Err(AuthErr::RateLimited));

    // Once window expires (> 2 * MAX_SKEW_SECS), front entries evict in O(1) and fresh requests pass!
    let later = base_now + 2 * MAX_SKEW_SECS + 5;
    let req_fresh = make_req(later, "dd00000000000001");
    assert!(auth.verify(&req_fresh, later).is_ok());
}

#[test]
fn rt31_capability_discovery_has_zero_hardcoded_ports() {
    let ep_a = format!("{}:49152", std::net::Ipv4Addr::new(192, 0, 2, 50));
    let ep_b = format!("{}:49153", std::net::Ipv4Addr::new(192, 0, 2, 51));
    let status = format!(
        r#"{{
        "ok": true,
        "serves": [
            {{"name": "ce-ml.stage1", "listen": "{ep_a}", "allowed_caps": ["ce-ml.stage1"], "enabled": true}},
            {{"name": "disabled-svc", "listen": "{ep_b}", "allowed_caps": ["ce-ml.stage1"], "enabled": false}}
        ]
    }}"#
    );
    let eps = parse_scale_capability_serves(&status, "ce-ml.stage1");
    assert_eq!(eps, vec![ep_a]);
}

#[test]
fn rt31_replay_cache_monotonic_o1_under_adversarial_skew() {
    let sk = test_key(0x78);
    let auth = Auth::with_replay_cap([*sk.verifying_key().as_bytes()], 3).unwrap();
    let base_now = 1_800_000_000u64;

    let make_req = |ts: u64, nonce: &str| {
        let headers: Vec<(String, String)> =
            sign_request_with(&sk, "GET", "/api/alice/status", b"", ts, nonce)
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
        HttpReq {
            method: "GET".into(),
            path: "/api/alice/status".into(),
            headers,
            body: Vec::new(),
        }
    };

    // First request has max future skew (+MAX_SKEW_SECS); next two have max past skew (-MAX_SKEW_SECS).
    assert!(auth.verify(&make_req(base_now + MAX_SKEW_SECS, "aa11000000000001"), base_now).is_ok());
    assert!(auth.verify(&make_req(base_now - MAX_SKEW_SECS, "aa11000000000002"), base_now).is_ok());
    assert!(auth.verify(&make_req(base_now - MAX_SKEW_SECS, "aa11000000000003"), base_now).is_ok());

    // At hard cap -> strict O(1) RateLimited without O(N) retain scan.
    assert_eq!(
        auth.verify(&make_req(base_now, "aa11000000000004"), base_now),
        Err(AuthErr::RateLimited)
    );
    // Replaying an existing nonce still returns Replay (not RateLimited).
    assert_eq!(
        auth.verify(&make_req(base_now + MAX_SKEW_SECS, "aa11000000000001"), base_now),
        Err(AuthErr::Replay)
    );

    // After 2 * MAX_SKEW_SECS + 1, front monotonic entry evicts in O(1) even though entry #1 had +60s ts!
    let later = base_now + 2 * MAX_SKEW_SECS + 1;
    assert!(auth.verify(&make_req(later, "aa11000000000005"), later).is_ok());
}

#[test]
fn rt31_per_key_replay_quota_prevents_cross_peer_starvation() {
    let sk1 = test_key(0x79);
    let sk2 = test_key(0x7a);
    let auth = Auth::with_replay_limits(
        [*sk1.verifying_key().as_bytes(), *sk2.verifying_key().as_bytes()],
        6,
        2, // each key limited to 2 in-window nonces
    )
    .unwrap();
    let base_now = 1_800_000_000u64;

    let make_req = |sk: &SigningKey, ts: u64, nonce: &str| {
        let headers: Vec<(String, String)> =
            sign_request_with(sk, "GET", "/api/alice/status", b"", ts, nonce)
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
        HttpReq {
            method: "GET".into(),
            path: "/api/alice/status".into(),
            headers,
            body: Vec::new(),
        }
    };

    // Noisy peer sk1 fills its per-key quota (2).
    assert!(auth.verify(&make_req(&sk1, base_now, "f100000000000001"), base_now).is_ok());
    assert!(auth.verify(&make_req(&sk1, base_now, "f100000000000002"), base_now).is_ok());
    assert_eq!(
        auth.verify(&make_req(&sk1, base_now, "f100000000000003"), base_now),
        Err(AuthErr::RateLimited)
    );

    // Honest peer sk2 MUST still succeed (cannot be starved by sk1!).
    assert!(auth.verify(&make_req(&sk2, base_now, "f200000000000001"), base_now).is_ok());
    assert!(auth.verify(&make_req(&sk2, base_now, "f200000000000002"), base_now).is_ok());

    // Advance past window to evict old entries, then simulate backward NTP clock jump:
    // replaying old timestamp MUST fail with Stale (monotonic t0 floor).
    let later = base_now + 2 * MAX_SKEW_SECS + 10;
    assert!(auth.verify(&make_req(&sk1, later, "f100000000000004"), later).is_ok());
    assert_eq!(
        auth.verify(&make_req(&sk1, base_now, "f100000000000001"), base_now),
        Err(AuthErr::Stale)
    );
}

#[test]
fn rt31_ce_disc_1_signed_udp_capability_roundtrip_and_fail_closed() {
    let sk_good = test_key(0x81);
    let sk_good2 = test_key(0x83);
    let sk_evil = test_key(0x82);
    let mut trusted = std::collections::HashSet::new();
    trusted.insert(*sk_good.verifying_key().as_bytes());
    trusted.insert(*sk_good2.verifying_key().as_bytes());

    // Bind UDP socket ONCE and hand it directly to listener thread (zero drop-rebind race!).
    let bound_sock = bind_reusable_udp(std::net::SocketAddrV4::new(std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    let listen_addr = match bound_sock.local_addr().unwrap() {
        std::net::SocketAddr::V4(v4) => v4,
        _ => panic!("expected v4"),
    };

    let trusted_bg = trusted.clone();
    let handle = std::thread::spawn(move || {
        discover_lan_capabilities_on_sock(
            bound_sock,
            false,
            Some("compute.llm.shard"),
            Duration::from_millis(250),
            Some(&trusted_bg),
        )
    });

    // 1. Untrusted key advert MUST be rejected fail-closed.
    let mut evil_adv = ShardNodeCapability {
        node_id: String::new(),
        node_name: "evil".into(),
        model: "qwen4-35b-a3b".into(),
        cap: "compute.llm.shard".into(),
        ce_uri: "cell://llm/qwen4-35b-a3b".into(),
        door_addr: "127.0.0.1:41111".into(),
        org_tags: vec![],
        ram_free_mb: 16384,
        vram_free_mb: 6144,
        load_pct: 5,
        rtt_ms: 1,
        region: String::new(),
        meta_json: String::new(),
        ts_unix: now_secs(),
        ttl_s: 60,
        sig_hex: String::new(),
    };
    evil_adv.sign(&sk_evil);
    let _ = broadcast_capability_to(&evil_adv, listen_addr);

    // 2. Trusted key advert (raw ShardNodeCapability) with empty region/meta_json defaults to "lan"/"{}"
    //    and legacy `cell://` URI normalizes to `ce://`.
    let mut good_adv = ShardNodeCapability {
        node_id: String::new(),
        node_name: "peer-a".into(),
        model: "qwen4-35b-a3b".into(),
        cap: "compute.llm.shard".into(),
        ce_uri: "cell://llm/qwen4-35b-a3b".into(),
        door_addr: "127.0.0.1:42222".into(),
        org_tags: vec!["org-ce".into()],
        ram_free_mb: 16384,
        vram_free_mb: 6144,
        load_pct: 12,
        rtt_ms: 2,
        region: String::new(),
        meta_json: String::new(),
        ts_unix: now_secs(),
        ttl_s: 60,
        sig_hex: String::new(),
    };
    good_adv.sign(&sk_good);
    assert_eq!(good_adv.ce_uri, "ce://llm/qwen4-35b-a3b");
    assert_eq!(good_adv.region, "lan");
    assert_eq!(good_adv.meta_json, "{}");
    broadcast_capability_to(&good_adv, listen_addr).unwrap();

    // 3. Trusted key advert wrapped in `cell.registry` v3 `LanFrame::Advert` envelope MUST also decode!
    let mut reg_adv = ShardNodeCapability {
        node_id: String::new(),
        node_name: "peer-b".into(),
        model: "qwen4-35b-a3b".into(),
        cap: "compute.llm.shard".into(),
        ce_uri: "ce://llm/qwen4-35b-a3b".into(),
        door_addr: "127.0.0.1:42223".into(),
        org_tags: vec![],
        ram_free_mb: 32768,
        vram_free_mb: 0,
        load_pct: 10,
        rtt_ms: 3,
        region: "lan".into(),
        meta_json: "{}".into(),
        ts_unix: now_secs(),
        ttl_s: 60,
        sig_hex: String::new(),
    };
    reg_adv.sign(&sk_good2);
    let lan_frame = serde_json::json!({"frame": "Advert", "data": reg_adv}).to_string();
    let sender = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    sender.send_to(lan_frame.as_bytes(), listen_addr).unwrap();

    // 4. Reject tampered door_addr, pipe-delimiter injection, and unspecified 0.0.0.0:<port>.
    let mut tampered = good_adv.clone();
    tampered.door_addr = "127.0.0.1:49999".into();
    assert_eq!(tampered.verify(Some(&trusted), now_secs()), Err(AuthErr::BadSignature));

    let mut pipe_inj = good_adv.clone();
    pipe_inj.node_name = "bad|name".into();
    pipe_inj.sign(&sk_good);
    assert_eq!(pipe_inj.verify(Some(&trusted), now_secs()), Err(AuthErr::Malformed));

    let mut unspec = good_adv.clone();
    unspec.door_addr = "0.0.0.0:42222".into();
    unspec.sign(&sk_good);
    assert_eq!(unspec.verify(Some(&trusted), now_secs()), Err(AuthErr::Malformed));

    // 5. parse_registry_find_cap MUST reject untrusted/tampered adverts and return only verified ones.
    let reg_json = serde_json::json!([evil_adv, tampered, good_adv]).to_string();
    assert_eq!(
        parse_registry_find_cap(&reg_json, &trusted, now_secs()),
        vec!["127.0.0.1:42222".to_string()]
    );

    let mut found = handle.join().unwrap();
    found.sort_by(|a, b| a.door_addr.cmp(&b.door_addr));
    assert_eq!(found.len(), 2, "both raw ShardNodeCapability and LanFrame::Advert must survive: {found:?}");
    assert_eq!(found[0].door_addr, "127.0.0.1:42222");
    assert_eq!(found[1].door_addr, "127.0.0.1:42223");
}
