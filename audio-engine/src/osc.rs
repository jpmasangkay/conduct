use std::io::ErrorKind;
use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use rosc::{decoder, encoder, OscMessage, OscPacket, OscType};
use rtrb::{Consumer, Producer};

use crate::engine::{DEFAULT_CHORD_VELOCITY, MAX_CHORD_NOTES, PRESETS};
use crate::filter::sanitize_unit;

/// Localhost-only inbound OSC command port (`127.0.0.1:9000`).
pub const DEFAULT_OSC_IN_PORT: u16 = 9000;
/// Localhost-only outbound waveform telemetry port (`127.0.0.1:9001`).
pub const DEFAULT_WAVE_OUT_PORT: u16 = 9001;
/// Number of downsampled mono float samples per `/vis/wave` packet.
pub const WAVE_SAMPLES: usize = 128;
/// Target `/vis/wave` packet rate (~40 Hz).
pub const TARGET_WAVE_HZ: u32 = 40;
/// Maximum inbound UDP datagram size accepted.
const MAX_UDP_PACKET_BYTES: usize = 2048;
/// Explicit recursion bound when unpacking nested OSC bundles.
const MAX_OSC_BUNDLE_DEPTH: usize = 4;
/// Explicit cap on OSC messages processed from a single UDP datagram.
const MAX_MESSAGES_PER_DATAGRAM: usize = 32;

/// Copy-only command pushed across the lock-free `rtrb` SPSC ring buffer to the audio callback.
/// Contains zero heap pointers so neither pushing nor popping ever touches the global allocator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SynthCommand {
    Chord {
        notes: [i32; MAX_CHORD_NOTES],
        len: u8,
        velocity: i32,
    },
    Preset(usize),
    Volume(f32),
    Filter(f32),
    Panic,
    Quit,
}

impl SynthCommand {
    #[inline]
    pub fn chord(slice: &[i32], velocity: i32) -> Self {
        let mut notes = [0i32; MAX_CHORD_NOTES];
        let count = slice.len().min(MAX_CHORD_NOTES);
        notes[..count].copy_from_slice(&slice[..count]);
        Self::Chord {
            notes,
            len: count as u8,
            velocity,
        }
    }
}

/// Fixed-size downsampled mono audio slice sent lock-free from the audio callback to the UDP sender.
#[derive(Clone, Copy, Debug)]
pub struct WaveformFrame {
    pub samples: [f32; WAVE_SAMPLES],
}

impl Default for WaveformFrame {
    fn default() -> Self {
        Self {
            samples: [0.0; WAVE_SAMPLES],
        }
    }
}

/// Lock-free real-time downsampler owned exclusively by the audio callback.
/// Box-averages mono audio frames and pushes `128`-float slices at ~40 Hz with zero allocations.
pub struct WaveformDecimator {
    decim_factor: u32,
    inv_decim_factor: f32,
    decim_count: u32,
    mono_accum: f32,
    sample_idx: usize,
    frame_buf: [f32; WAVE_SAMPLES],
}

impl WaveformDecimator {
    pub fn new(sample_rate_hz: u32) -> Self {
        assert!(
            (8_000..=384_000).contains(&sample_rate_hz),
            "invalid sample_rate_hz: {sample_rate_hz}"
        );
        let denom = TARGET_WAVE_HZ * (WAVE_SAMPLES as u32); // 40 * 128 = 5120
        // Round to nearest integer decimation factor (e.g. 48000 / 5120 -> 9 => ~41.7 Hz;
        // 44100 / 5120 -> 9 => ~38.3 Hz).
        let decim_factor = ((sample_rate_hz + (denom / 2)) / denom).max(1);
        assert!(decim_factor >= 1);

        Self {
            decim_factor,
            inv_decim_factor: 1.0 / (decim_factor as f32),
            decim_count: 0,
            mono_accum: 0.0,
            sample_idx: 0,
            frame_buf: [0.0; WAVE_SAMPLES],
        }
    }

    #[inline]
    pub fn push_stereo_sample(
        &mut self,
        left: f32,
        right: f32,
        wave_tx: &mut Producer<WaveformFrame>,
    ) {
        let mono = 0.5 * (left + right);
        self.mono_accum += mono;
        self.decim_count += 1;

        if self.decim_count >= self.decim_factor {
            self.frame_buf[self.sample_idx] = self.mono_accum * self.inv_decim_factor;
            self.mono_accum = 0.0;
            self.decim_count = 0;
            self.sample_idx += 1;

            if self.sample_idx >= WAVE_SAMPLES {
                // Non-blocking SPSC push: if consumer falls behind, drop newest slice cleanly
                // rather than blocking the real-time WASAPI thread.
                let _ = wave_tx.push(WaveformFrame {
                    samples: self.frame_buf,
                });
                self.sample_idx = 0;
            }
        }
    }
}

/// Parse a single `OscMessage` at the system boundary into a refined `SynthCommand`.
pub fn parse_osc_message(msg: &OscMessage) -> Result<SynthCommand, String> {
    match msg.addr.as_str() {
        "/synth/chord" => {
            let mut notes = [0i32; MAX_CHORD_NOTES];
            let mut count = 0usize;

            for arg in msg.args.iter().take(MAX_CHORD_NOTES) {
                let raw_note = match *arg {
                    OscType::Int(n) => n,
                    OscType::Long(n) => i32::try_from(n)
                        .map_err(|_| format!("/synth/chord note out of i32 range: {n}"))?,
                    ref other => {
                        return Err(format!(
                            "/synth/chord expected int32 MIDI notes, got {other:?}"
                        ));
                    }
                };
                if !(0..=127).contains(&raw_note) {
                    return Err(format!(
                        "/synth/chord MIDI note {raw_note} out of valid 0..=127 range"
                    ));
                }
                notes[count] = raw_note;
                count += 1;
            }

            let velocity = if count == 0 {
                0
            } else {
                DEFAULT_CHORD_VELOCITY
            };
            assert!(count <= MAX_CHORD_NOTES);
            Ok(SynthCommand::Chord {
                notes,
                len: count as u8,
                velocity,
            })
        }
        "/synth/volume" => {
            let raw = extract_single_float(&msg.args, "/synth/volume")?;
            Ok(SynthCommand::Volume(sanitize_unit(raw)))
        }
        "/synth/filter" => {
            let raw = extract_single_float(&msg.args, "/synth/filter")?;
            Ok(SynthCommand::Filter(sanitize_unit(raw)))
        }
        "/synth/preset" => {
            if msg.args.len() != 1 {
                return Err(format!(
                    "/synth/preset expected exactly 1 int32 arg, got {}",
                    msg.args.len()
                ));
            }
            let raw_idx = match msg.args[0] {
                OscType::Int(i) => i,
                OscType::Long(i) => i32::try_from(i)
                    .map_err(|_| format!("/synth/preset index out of range: {i}"))?,
                ref other => {
                    return Err(format!(
                        "/synth/preset expected int32 in 0..={}, got {other:?}",
                        PRESETS.len() - 1
                    ));
                }
            };
            if raw_idx < 0 || (raw_idx as usize) >= PRESETS.len() {
                return Err(format!(
                    "/synth/preset index {raw_idx} out of bounds (expected 0..={})",
                    PRESETS.len() - 1
                ));
            }
            Ok(SynthCommand::Preset(raw_idx as usize))
        }
        "/synth/panic" => {
            if !msg.args.is_empty() {
                return Err(format!(
                    "/synth/panic expected 0 arguments, got {}",
                    msg.args.len()
                ));
            }
            Ok(SynthCommand::Panic)
        }
        "/synth/quit" => {
            if !msg.args.is_empty() {
                return Err(format!(
                    "/synth/quit expected 0 arguments, got {}",
                    msg.args.len()
                ));
            }
            Ok(SynthCommand::Quit)
        }
        unknown => Err(format!("Unsupported OSC address '{unknown}'")),
    }
}

fn extract_single_float(args: &[OscType], addr: &str) -> Result<f32, String> {
    if args.len() != 1 {
        return Err(format!(
            "{addr} expected exactly 1 float32 arg, got {}",
            args.len()
        ));
    }
    let val = match args[0] {
        OscType::Float(v) => v,
        OscType::Double(v) => v as f32,
        OscType::Int(v) => v as f32,
        ref other => {
            return Err(format!("{addr} expected float32 in 0.0..=1.0, got {other:?}"));
        }
    };
    if !val.is_finite() {
        return Err(format!("{addr} rejected non-finite float value"));
    }
    Ok(val)
}

/// Decode a raw UDP datagram into bounded `SynthCommand`s (enforcing explicit bundle recursion depth).
pub fn decode_datagram_commands(
    datagram: &[u8],
    out: &mut [Option<SynthCommand>; MAX_MESSAGES_PER_DATAGRAM],
) -> Result<usize, String> {
    let (_, packet) =
        decoder::decode_udp(datagram).map_err(|e| format!("Malformed OSC datagram: {e}"))?;
    let mut written = 0usize;
    collect_packet_commands(&packet, 0, out, &mut written)?;
    assert!(written <= MAX_MESSAGES_PER_DATAGRAM);
    Ok(written)
}

fn collect_packet_commands(
    packet: &OscPacket,
    depth: usize,
    out: &mut [Option<SynthCommand>; MAX_MESSAGES_PER_DATAGRAM],
    written: &mut usize,
) -> Result<(), String> {
    if depth > MAX_OSC_BUNDLE_DEPTH {
        return Err(format!(
            "OSC bundle exceeded maximum nesting depth ({MAX_OSC_BUNDLE_DEPTH})"
        ));
    }
    if *written >= MAX_MESSAGES_PER_DATAGRAM {
        return Ok(());
    }

    match packet {
        OscPacket::Message(msg) => {
            let cmd = parse_osc_message(msg)?;
            out[*written] = Some(cmd);
            *written += 1;
            Ok(())
        }
        OscPacket::Bundle(bundle) => {
            for item in bundle.content.iter().take(MAX_MESSAGES_PER_DATAGRAM) {
                if *written >= MAX_MESSAGES_PER_DATAGRAM {
                    break;
                }
                collect_packet_commands(item, depth + 1, out, written)?;
            }
            Ok(())
        }
    }
}

/// Bind an inbound UDP socket strictly to `127.0.0.1:<port>`.
pub fn bind_localhost_udp(port: u16) -> Result<UdpSocket, String> {
    let bind_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, port);
    assert_eq!(
        *bind_addr.ip(),
        Ipv4Addr::new(127, 0, 0, 1),
        "UDP sockets must bind strictly to 127.0.0.1"
    );

    let socket = UdpSocket::bind(bind_addr)
        .map_err(|e| format!("Failed binding UDP socket to {bind_addr}: {e}"))?;
    socket
        .set_read_timeout(Some(Duration::from_millis(25)))
        .map_err(|e| format!("Failed configuring read timeout on {bind_addr}: {e}"))?;
    Ok(socket)
}

/// Poll `socket` for one read window (waking immediately on packet arrival, or after 25 ms timeout
/// so the supervisor loop can check `running` and `stream_invalidated`).
pub fn poll_osc_socket_once(
    socket: &UdpSocket,
    cmd_tx: &mut Producer<SynthCommand>,
    running: &AtomicBool,
) {
    let mut recv_buf = [0u8; MAX_UDP_PACKET_BYTES];
    let mut parsed_cmds: [Option<SynthCommand>; MAX_MESSAGES_PER_DATAGRAM] =
        [None; MAX_MESSAGES_PER_DATAGRAM];

    match socket.recv_from(&mut recv_buf) {
        Ok((len, src_addr)) => {
            if !src_addr.ip().is_loopback() {
                return;
            }
            let slice = &recv_buf[..len.min(MAX_UDP_PACKET_BYTES)];
            match decode_datagram_commands(slice, &mut parsed_cmds) {
                Ok(count) => {
                    for item in parsed_cmds.iter_mut().take(count) {
                        if let Some(cmd) = item.take() {
                            if cmd == SynthCommand::Quit {
                                let _ = cmd_tx.push(SynthCommand::Panic);
                                running.store(false, Ordering::SeqCst);
                            } else {
                                let _ = cmd_tx.push(cmd);
                            }
                        }
                    }
                }
                Err(err) => {
                    eprintln!("[osc-in] Ignored invalid packet: {err}");
                }
            }
        }
        Err(err) => match err.kind() {
            ErrorKind::WouldBlock
            | ErrorKind::TimedOut
            | ErrorKind::ConnectionReset
            | ErrorKind::Interrupted => {}
            other => {
                eprintln!("[osc-in] Socket receive error ({other}): {err}");
                thread::sleep(Duration::from_millis(10));
            }
        },
    }
}

/// Spawn the outbound `/vis/wave` UDP telemetry sender thread (`127.0.0.1:0` -> `127.0.0.1:<wave_port>`).
/// Reuses a single pre-allocated packet & byte buffer so steady-state sending performs zero heap allocations.
pub fn spawn_waveform_sender_thread(
    mut wave_rx: Consumer<WaveformFrame>,
    wave_port: u16,
    running: Arc<AtomicBool>,
) -> Result<thread::JoinHandle<()>, String> {
    let local_bind = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0);
    let target_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, wave_port);
    assert_eq!(*local_bind.ip(), Ipv4Addr::LOCALHOST);
    assert_eq!(*target_addr.ip(), Ipv4Addr::LOCALHOST);

    let socket = UdpSocket::bind(local_bind)
        .map_err(|e| format!("Failed binding waveform sender UDP socket on {local_bind}: {e}"))?;
    socket
        .set_nonblocking(true)
        .map_err(|e| format!("Failed setting waveform UDP socket nonblocking: {e}"))?;

    thread::Builder::new()
        .name("osc-wave-sender".to_string())
        .spawn(move || {
            let mut packet = OscPacket::Message(OscMessage {
                addr: "/vis/wave".to_string(),
                args: vec![OscType::Float(0.0); WAVE_SAMPLES],
            });
            let mut wire_buf: Vec<u8> = Vec::with_capacity(1024);

            while running.load(Ordering::Relaxed) {
                let mut sent_any = false;
                // Bounded drain per wakeup so shutdown responsiveness stays tight.
                for _ in 0..16 {
                    let Ok(frame) = wave_rx.pop() else {
                        break;
                    };
                    sent_any = true;

                    if let OscPacket::Message(ref mut msg) = packet {
                        for (dst, &sample) in msg.args.iter_mut().zip(frame.samples.iter()) {
                            let clean = if sample.is_finite() {
                                sample.clamp(-1.0, 1.0)
                            } else {
                                0.0
                            };
                            *dst = OscType::Float(clean);
                        }
                    }

                    wire_buf.clear();
                    if encoder::encode_into(&packet, &mut wire_buf).is_ok() {
                        match socket.send_to(&wire_buf, target_addr) {
                            Ok(_) => {}
                            Err(err) => match err.kind() {
                                // Ignore Windows WSAECONNRESET / EWOULDBLOCK when Python HUD
                                // is not listening on 127.0.0.1:9001 yet or has closed.
                                ErrorKind::ConnectionReset
                                | ErrorKind::WouldBlock
                                | ErrorKind::TimedOut
                                | ErrorKind::Interrupted => {}
                                _ => {}
                            },
                        }
                    }
                }

                if !sent_any {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        })
        .map_err(|e| format!("Failed spawning waveform sender thread: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osc_commands_roundtrip_and_validate_bounds() {
        let chord_pkt = OscPacket::Message(OscMessage {
            addr: "/synth/chord".to_string(),
            args: vec![OscType::Int(60), OscType::Int(64), OscType::Int(67)],
        });
        let raw = encoder::encode(&chord_pkt).expect("encode chord");
        let mut out = [None; MAX_MESSAGES_PER_DATAGRAM];
        let count = decode_datagram_commands(&raw, &mut out).expect("decode chord");
        assert_eq!(count, 1);
        assert_eq!(
            out[0],
            Some(SynthCommand::chord(&[60, 64, 67], DEFAULT_CHORD_VELOCITY))
        );

        // Empty /synth/chord => release all (velocity 0, len 0)
        let mute_pkt = OscPacket::Message(OscMessage {
            addr: "/synth/chord".to_string(),
            args: vec![],
        });
        let mute_raw = encoder::encode(&mute_pkt).expect("encode empty chord");
        let count = decode_datagram_commands(&mute_raw, &mut out).expect("decode empty chord");
        assert_eq!(count, 1);
        assert_eq!(out[0], Some(SynthCommand::chord(&[], 0)));

        // Out-of-bounds preset must be rejected at the boundary
        let bad_preset = OscMessage {
            addr: "/synth/preset".to_string(),
            args: vec![OscType::Int(9)],
        };
        assert!(parse_osc_message(&bad_preset).is_err());

        // Valid preset, volume, filter, and panic
        assert_eq!(
            parse_osc_message(&OscMessage {
                addr: "/synth/preset".to_string(),
                args: vec![OscType::Int(3)],
            }),
            Ok(SynthCommand::Preset(3))
        );
        assert_eq!(
            parse_osc_message(&OscMessage {
                addr: "/synth/volume".to_string(),
                args: vec![OscType::Float(1.5)],
            }),
            Ok(SynthCommand::Volume(1.0))
        );
        assert_eq!(
            parse_osc_message(&OscMessage {
                addr: "/synth/filter".to_string(),
                args: vec![OscType::Float(0.25)],
            }),
            Ok(SynthCommand::Filter(0.25))
        );
        assert_eq!(
            parse_osc_message(&OscMessage {
                addr: "/synth/panic".to_string(),
                args: vec![],
            }),
            Ok(SynthCommand::Panic)
        );
    }

    #[test]
    fn waveform_decimator_emits_128_sample_frames_near_40hz() {
        let sr = 48_000u32;
        let mut decim = WaveformDecimator::new(sr);
        let (mut tx, mut rx) = rtrb::RingBuffer::<WaveformFrame>::new(64);

        // Simulate 1 full second (48,000 stereo frames) of a 0.5 amplitude DC test signal.
        for _ in 0..sr {
            decim.push_stereo_sample(0.5, 0.5, &mut tx);
        }

        let mut frame_count = 0usize;
        while let Ok(frame) = rx.pop() {
            frame_count += 1;
            assert_eq!(frame.samples.len(), WAVE_SAMPLES);
            assert!((frame.samples[0] - 0.5).abs() < 1.0e-4);
        }

        // At 48 kHz with decimation factor 9 and 128 samples/frame: 48000 / 1152 = 41 full frames/sec.
        assert!(
            (38..=45).contains(&frame_count),
            "expected ~40 waveform frames/sec, got {frame_count}"
        );
    }
}
