use std::time::{Duration, Instant};

use midir::{MidiOutput, MidiOutputConnection};

use crate::engine::{DEFAULT_CHORD_VELOCITY, MAX_CHORD_NOTES, PRESETS};
use crate::filter::sanitize_unit;

/// MIDI Channel 1 status nibble (`0`).
const MIDI_CH: u8 = 0;
/// Companion MIDI Channel 2 status nibble (`1`) for soft motif accompaniment.
const MIDI_COMPANION_CH: u8 = 1;
/// Plucked chord strum stagger (24 ms per note, matching `ChordEngine`).
const MIDI_STRUM_STEP: Duration = Duration::from_millis(24);
/// Maximum concurrent timed arpeggio MIDI note-offs tracked off-callback.
const MAX_MIDI_ARP_GATES: usize = 16;
/// Pitch-bend range configured via RPN 0,0 (±12 semitones for Phase 7 Theremin glides).
pub const PITCH_BEND_SEMITONES: u8 = 12;
/// Upper bound on MIDI ports enumerated.
const MAX_ENUMERATED_PORTS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MidiPortKind {
    Loopback,
    Hardware,
    BuiltinWavetable,
}

impl MidiPortKind {
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Loopback => "loopback",
            Self::Hardware => "hardware",
            Self::BuiltinWavetable => "wavetable",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MidiPortInfo {
    pub sorted_index: usize,
    pub raw_port_index: usize,
    pub name: String,
    pub kind: MidiPortKind,
}

pub fn classify_port_name(name: &str) -> MidiPortKind {
    let lower = name.to_ascii_lowercase();
    if lower.contains("microsoft gs wavetable") {
        return MidiPortKind::BuiltinWavetable;
    }
    let loopback_markers = [
        "conduct",
        "loopmidi",
        "loopbe",
        "virtual",
        "loopback",
        "iac",
        "midi through",
        "tevirtualmidi",
    ];
    if loopback_markers.iter().any(|m| lower.contains(m)) {
        MidiPortKind::Loopback
    } else {
        MidiPortKind::Hardware
    }
}

/// Enumerate system MIDI output ports, prioritizing virtual loopback ports first,
/// external hardware second, and Windows built-in GS Wavetable last.
pub fn enumerate_midi_ports() -> Vec<MidiPortInfo> {
    let Ok(midi_out) = MidiOutput::new("Conduct-Probe") else {
        return Vec::new();
    };
    let ports = midi_out.ports();
    let mut raw_entries: Vec<(usize, String, MidiPortKind)> = Vec::new();

    for (raw_idx, port) in ports.iter().take(MAX_ENUMERATED_PORTS).enumerate() {
        if let Ok(name) = midi_out.port_name(port) {
            let kind = classify_port_name(&name);
            raw_entries.push((raw_idx, name, kind));
        }
    }

    raw_entries.sort_by_key(|(_, _, kind)| match kind {
        MidiPortKind::Loopback => 0u8,
        MidiPortKind::Hardware => 1u8,
        MidiPortKind::BuiltinWavetable => 2u8,
    });

    raw_entries
        .into_iter()
        .enumerate()
        .map(|(sorted_index, (raw_port_index, name, kind))| MidiPortInfo {
            sorted_index,
            raw_port_index,
            name,
            kind,
        })
        .collect()
}

/// Abstraction over a 3-byte MIDI wire sink so unit tests run deterministically without OS drivers.
pub trait MidiSink {
    fn send_3(&mut self, status: u8, data1: u8, data2: u8);
    fn send_2(&mut self, status: u8, data1: u8);
}

impl MidiSink for MidiOutputConnection {
    #[inline]
    fn send_3(&mut self, status: u8, data1: u8, data2: u8) {
        let _ = self.send(&[status, data1 & 0x7F, data2 & 0x7F]);
    }

    #[inline]
    fn send_2(&mut self, status: u8, data1: u8) {
        let _ = self.send(&[status, data1 & 0x7F]);
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingMidiStrum {
    note: u8,
    velocity: u8,
    due_at: Instant,
}

#[derive(Clone, Copy, Debug)]
struct PendingMidiArpGate {
    channel: u8,
    note: u8,
    due_at: Instant,
}

/// Off-audio-thread MIDI Channel 1/2 state machine (chords, strum, arp, lead, CCs, pitch bend, panic).
pub struct MidiOutEngine<S: MidiSink> {
    sink: Option<S>,
    preset_index: usize,
    sounding_chord_mask: u128,
    target_chord_mask: u128,
    active_lead_note: Option<u8>,
    strum_queue: [Option<PendingMidiStrum>; MAX_CHORD_NOTES],
    strum_len: usize,
    arp_gates: [Option<PendingMidiArpGate>; MAX_MIDI_ARP_GATES],
    last_cc_vol: u8,
    last_cc_flt: u8,
    last_cc_expr: u8,
    last_cc_vib: u8,
    last_bend_14: u16,
}

impl<S: MidiSink> MidiOutEngine<S> {
    pub fn new() -> Self {
        Self {
            sink: None,
            preset_index: 0,
            sounding_chord_mask: 0,
            target_chord_mask: 0,
            active_lead_note: None,
            strum_queue: [None; MAX_CHORD_NOTES],
            strum_len: 0,
            arp_gates: [None; MAX_MIDI_ARP_GATES],
            last_cc_vol: u8::MAX,
            last_cc_flt: u8::MAX,
            last_cc_expr: 127,
            last_cc_vib: 0,
            last_bend_14: 8192,
        }
    }

    #[inline]
    pub fn has_pending_strum(&self) -> bool {
        self.sink.is_some()
            && (self.strum_len > 0 || self.arp_gates.iter().any(Option::is_some))
    }

    pub fn attach_sink(&mut self, new_sink: Option<S>) {
        self.all_notes_off();
        self.sink = new_sink;
        self.last_cc_vol = u8::MAX;
        self.last_cc_flt = u8::MAX;
        self.last_cc_expr = 127;
        self.last_cc_vib = 0;
        self.last_bend_14 = 8192;

        if let Some(ref mut s) = self.sink {
            // Configure RPN 0,0 Pitch Bend Sensitivity = +/-12 semitones on Channel 1
            s.send_3(0xB0 | MIDI_CH, 101, 0);
            s.send_3(0xB0 | MIDI_CH, 100, 0);
            s.send_3(0xB0 | MIDI_CH, 6, PITCH_BEND_SEMITONES);
            s.send_3(0xB0 | MIDI_CH, 38, 0);
            s.send_3(0xB0 | MIDI_CH, 101, 127);
            s.send_3(0xB0 | MIDI_CH, 100, 127);
            // Center pitch bend (8192 = 0x2000 -> LSB 0, MSB 64)
            s.send_3(0xE0 | MIDI_CH, 0, 64);
            // Default Expression CC 11 = 127 so DAW synths play audibly immediately
            s.send_3(0xB0 | MIDI_CH, 11, 127);
            let spec = PRESETS[self.preset_index];
            s.send_3(0xB0 | MIDI_CH, 0, spec.bank.clamp(0, 127) as u8);
            s.send_3(0xB0 | MIDI_CH, 32, 0);
            s.send_2(0xC0 | MIDI_CH, spec.program.clamp(0, 127) as u8);
        }
    }

    pub fn set_preset(&mut self, index: usize) {
        let clamped = index.min(PRESETS.len() - 1);
        self.preset_index = clamped;
        if let Some(ref mut s) = self.sink {
            let prog = PRESETS[clamped].program.clamp(0, 127) as u8;
            s.send_2(0xC0 | MIDI_CH, prog);
        }
    }

    pub fn set_chord(&mut self, notes: &[i32], velocity: i32, now: Instant) {
        let mut target_mask: u128 = 0;
        let vel_u8 = velocity.clamp(0, 127) as u8;
        if vel_u8 > 0 {
            for &n in notes.iter().take(MAX_CHORD_NOTES) {
                if (0..128).contains(&n) {
                    target_mask |= 1u128 << (n as u32);
                }
            }
        }

        let Some(ref mut s) = self.sink else {
            self.target_chord_mask = target_mask;
            self.sounding_chord_mask = 0;
            self.strum_len = 0;
            return;
        };

        if target_mask != 0 {
            if self.last_cc_expr != 127 {
                self.last_cc_expr = 127;
                s.send_3(0xB0 | MIDI_CH, 11, 127);
            }
            if self.last_bend_14 != 8192 {
                self.last_bend_14 = 8192;
                s.send_3(0xE0 | MIDI_CH, 0, 64);
            }
            if self.last_cc_vib != 0 {
                self.last_cc_vib = 0;
                s.send_3(0xB0 | MIDI_CH, 1, 0);
            }
        }

        if target_mask == 0 {
            self.strum_len = 0;
            Self::release_mask_on_sink(s, self.sounding_chord_mask);
            Self::release_arp_gates_on_sink(s, &mut self.arp_gates);
            self.sounding_chord_mask = 0;
            self.target_chord_mask = 0;
            return;
        }

        let is_plucked = PRESETS[self.preset_index].plucked;
        if is_plucked {
            if target_mask == self.target_chord_mask {
                return;
            }
            let non_shared = self.sounding_chord_mask & !target_mask;
            Self::release_mask_on_sink(s, non_shared);
            self.sounding_chord_mask &= target_mask;
            self.strum_len = 0;
            self.target_chord_mask = target_mask;

            let mut mask = target_mask;
            let mut order = 0u32;
            while mask != 0 && self.strum_len < MAX_CHORD_NOTES {
                let note = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                let tapered = (vel_u8 as i32 - (order as i32) * 3).clamp(44, 127) as u8;
                if order == 0 {
                    let bit = 1u128 << (note as u32);
                    if (self.sounding_chord_mask & bit) != 0 {
                        s.send_3(0x80 | MIDI_CH, note, 0);
                    }
                    s.send_3(0x90 | MIDI_CH, note, tapered);
                    self.sounding_chord_mask |= bit;
                } else {
                    self.strum_queue[self.strum_len] = Some(PendingMidiStrum {
                        note,
                        velocity: tapered,
                        due_at: now + MIDI_STRUM_STEP * order,
                    });
                    self.strum_len += 1;
                }
                order += 1;
            }
            return;
        }

        self.strum_len = 0;
        let to_release = self.sounding_chord_mask & !target_mask;
        let to_trigger = target_mask & !self.sounding_chord_mask;
        Self::release_mask_on_sink(s, to_release);

        let mut trig = to_trigger;
        let trig_vel = if vel_u8 == 0 {
            DEFAULT_CHORD_VELOCITY as u8
        } else {
            vel_u8
        };
        while trig != 0 {
            let note = trig.trailing_zeros() as u8;
            trig &= trig - 1;
            s.send_3(0x90 | MIDI_CH, note, trig_vel);
        }

        self.sounding_chord_mask = target_mask;
        self.target_chord_mask = target_mask;
    }

    pub fn strum_held_chord(&mut self, velocity: u8, up_stroke: bool, now: Instant) {
        if self.target_chord_mask == 0 {
            return;
        }
        let Some(ref mut s) = self.sink else {
            return;
        };
        let mut notes = [0u8; MAX_CHORD_NOTES];
        let mut count = 0usize;
        let mut m = self.target_chord_mask;
        while m != 0 && count < MAX_CHORD_NOTES {
            notes[count] = m.trailing_zeros() as u8;
            m &= m - 1;
            count += 1;
        }
        if count == 0 {
            return;
        }

        self.strum_len = 0;
        let step = if up_stroke {
            Duration::from_millis(18)
        } else {
            MIDI_STRUM_STEP
        };

        let mut ordered = [0u8; MAX_CHORD_NOTES];
        let mut ordered_len = 0usize;
        if up_stroke {
            let stop_idx = if count >= 4 { 1 } else { 0 };
            for i in (stop_idx..count).rev() {
                ordered[ordered_len] = notes[i];
                ordered_len += 1;
            }
        } else {
            ordered[..count].copy_from_slice(&notes[..count]);
            ordered_len = count;
        }

        for (order, &note) in ordered[..ordered_len].iter().enumerate() {
            let tapered = (velocity as i32 - (order as i32) * 3).clamp(32, 127) as u8;
            if order == 0 {
                let bit = 1u128 << (note as u32);
                if (self.sounding_chord_mask & bit) != 0 {
                    s.send_3(0x80 | MIDI_CH, note, 0);
                }
                s.send_3(0x90 | MIDI_CH, note, tapered);
                self.sounding_chord_mask |= bit;
            } else if self.strum_len < MAX_CHORD_NOTES {
                self.strum_queue[self.strum_len] = Some(PendingMidiStrum {
                    note,
                    velocity: tapered,
                    due_at: now + step * (order as u32),
                });
                self.strum_len += 1;
            }
        }
    }

    pub fn trigger_arp_note(
        &mut self,
        note: u8,
        velocity: u8,
        duration_ms: u16,
        companion: bool,
        now: Instant,
    ) {
        let Some(ref mut s) = self.sink else {
            return;
        };
        let ch = if companion { MIDI_COMPANION_CH } else { MIDI_CH };
        let due_at = now + Duration::from_millis(duration_ms.clamp(20, 8000) as u64);

        let mut slot: Option<usize> = None;
        let mut earliest_idx = 0usize;
        let mut earliest_due = due_at;

        for (idx, item) in self.arp_gates.iter().enumerate() {
            if let Some(g) = item {
                if g.channel == ch && g.note == note {
                    slot = Some(idx);
                    break;
                }
                if g.due_at < earliest_due {
                    earliest_due = g.due_at;
                    earliest_idx = idx;
                }
            } else if slot.is_none() {
                slot = Some(idx);
            }
        }

        let target = slot.unwrap_or(earliest_idx);
        if let Some(prev) = self.arp_gates[target].take() {
            s.send_3(0x80 | prev.channel, prev.note, 0);
        }
        s.send_3(0x90 | ch, note & 0x7F, velocity.clamp(1, 127));
        self.arp_gates[target] = Some(PendingMidiArpGate {
            channel: ch,
            note: note & 0x7F,
            due_at,
        });
    }

    pub fn tick_strum(&mut self, now: Instant) {
        let Some(ref mut s) = self.sink else {
            self.strum_len = 0;
            self.arp_gates = [None; MAX_MIDI_ARP_GATES];
            return;
        };

        if self.strum_len > 0 {
            let mut write_idx = 0usize;
            for read_idx in 0..self.strum_len {
                if let Some(item) = self.strum_queue[read_idx] {
                    if now >= item.due_at {
                        let bit = 1u128 << (item.note as u32);
                        if (self.sounding_chord_mask & bit) != 0 {
                            s.send_3(0x80 | MIDI_CH, item.note, 0);
                        }
                        s.send_3(0x90 | MIDI_CH, item.note, item.velocity);
                        self.sounding_chord_mask |= bit;
                    } else {
                        self.strum_queue[write_idx] = Some(item);
                        write_idx += 1;
                    }
                }
            }
            for slot in &mut self.strum_queue[write_idx..self.strum_len] {
                *slot = None;
            }
            self.strum_len = write_idx;
        }

        for gate_slot in &mut self.arp_gates {
            if let Some(g) = *gate_slot {
                if now >= g.due_at {
                    s.send_3(0x80 | g.channel, g.note, 0);
                    *gate_slot = None;
                }
            }
        }
    }

    pub fn set_lead_note(&mut self, note: i32, velocity: i32) {
        let next_note = if (0..=127).contains(&note) && velocity > 0 {
            Some(note as u8)
        } else {
            None
        };
        let Some(ref mut s) = self.sink else {
            self.active_lead_note = next_note;
            return;
        };
        if next_note == self.active_lead_note {
            return;
        }
        if let Some(prev) = self.active_lead_note.take() {
            s.send_3(0x80 | MIDI_CH, prev, 0);
        }
        if let Some(n) = next_note {
            s.send_3(0x90 | MIDI_CH, n, velocity.clamp(1, 127) as u8);
            self.active_lead_note = Some(n);
        }
    }

    pub fn set_volume(&mut self, norm: f32) {
        let cc = (sanitize_unit(norm) * 127.0).round() as u8;
        if cc != self.last_cc_vol {
            self.last_cc_vol = cc;
            if let Some(ref mut s) = self.sink {
                s.send_3(0xB0 | MIDI_CH, 7, cc);
            }
        }
    }

    pub fn set_filter(&mut self, norm: f32) {
        let cc = (sanitize_unit(norm) * 127.0).round() as u8;
        if cc != self.last_cc_flt {
            self.last_cc_flt = cc;
            if let Some(ref mut s) = self.sink {
                s.send_3(0xB0 | MIDI_CH, 74, cc);
            }
        }
    }

    pub fn set_expression(&mut self, norm: f32) {
        let cc = (sanitize_unit(norm) * 127.0).round() as u8;
        if cc != self.last_cc_expr {
            self.last_cc_expr = cc;
            if let Some(ref mut s) = self.sink {
                s.send_3(0xB0 | MIDI_CH, 11, cc);
            }
        }
    }

    pub fn set_vibrato(&mut self, norm: f32) {
        let cc = (sanitize_unit(norm) * 127.0).round() as u8;
        if cc != self.last_cc_vib {
            self.last_cc_vib = cc;
            if let Some(ref mut s) = self.sink {
                s.send_3(0xB0 | MIDI_CH, 1, cc);
            }
        }
    }

    pub fn set_pitch_bend(&mut self, bend_unit: f32) {
        let clamped = if bend_unit.is_finite() {
            bend_unit.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let bend_14 = ((clamped * 8191.0) + 8192.0).round().clamp(0.0, 16383.0) as u16;
        if bend_14 != self.last_bend_14 {
            self.last_bend_14 = bend_14;
            if let Some(ref mut s) = self.sink {
                let lsb = (bend_14 & 0x7F) as u8;
                let msb = ((bend_14 >> 7) & 0x7F) as u8;
                s.send_3(0xE0 | MIDI_CH, lsb, msb);
            }
        }
    }

    /// Guarantee clean note release + CC 123 (All Notes Off) + pitch-bend center reset.
    pub fn all_notes_off(&mut self) {
        self.strum_len = 0;
        self.target_chord_mask = 0;
        if let Some(ref mut s) = self.sink {
            Self::release_mask_on_sink(s, self.sounding_chord_mask);
            Self::release_arp_gates_on_sink(s, &mut self.arp_gates);
            if let Some(lead) = self.active_lead_note.take() {
                s.send_3(0x80 | MIDI_CH, lead, 0);
            }
            s.send_3(0xB0 | MIDI_CH, 11, 127); // Expression full
            s.send_3(0xB0 | MIDI_CH, 1, 0); // Mod wheel off
            s.send_3(0xE0 | MIDI_CH, 0, 64); // Center pitch bend
            s.send_3(0xB0 | MIDI_CH, 123, 0); // CC 123: All Notes Off Ch 1
            s.send_3(0xB0 | MIDI_COMPANION_CH, 123, 0); // CC 123: All Notes Off Ch 2
        }
        self.arp_gates = [None; MAX_MIDI_ARP_GATES];
        self.sounding_chord_mask = 0;
        self.active_lead_note = None;
        self.last_cc_expr = 127;
        self.last_cc_vib = 0;
        self.last_bend_14 = 8192;
    }

    #[inline]
    fn release_mask_on_sink(sink: &mut S, mut mask: u128) {
        while mask != 0 {
            let note = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            sink.send_3(0x80 | MIDI_CH, note, 0);
        }
    }

    #[inline]
    fn release_arp_gates_on_sink(
        sink: &mut S,
        gates: &mut [Option<PendingMidiArpGate>; MAX_MIDI_ARP_GATES],
    ) {
        for slot in gates.iter_mut() {
            if let Some(g) = slot.take() {
                sink.send_3(0x80 | g.channel, g.note, 0);
            }
        }
    }
}

impl<S: MidiSink> Drop for MidiOutEngine<S> {
    fn drop(&mut self) {
        self.all_notes_off();
    }
}

/// Open a system `MidiOutputConnection` by `sorted_index` from `enumerate_midi_ports()`.
pub fn connect_sorted_midi_port(sorted_index: usize) -> Result<(MidiOutputConnection, String), String> {
    let descriptors = enumerate_midi_ports();
    let info = descriptors
        .get(sorted_index)
        .ok_or_else(|| format!("MIDI port index {sorted_index} out of range (found {})", descriptors.len()))?;

    let midi_out = MidiOutput::new("Conduct")
        .map_err(|e| format!("Failed initializing Windows MIDI output: {e}"))?;
    let ports = midi_out.ports();
    let raw_port = ports
        .get(info.raw_port_index)
        .ok_or_else(|| format!("MIDI port '{}' disappeared during open", info.name))?;

    let port_label = info.name.clone();
    let conn = midi_out
        .connect(raw_port, "Conduct-Out")
        .map_err(|e| format!("Failed connecting to MIDI port '{port_label}': {e}"))?;
    Ok((conn, port_label))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockMidiSink {
        events: Vec<Vec<u8>>,
    }

    impl MidiSink for MockMidiSink {
        fn send_3(&mut self, status: u8, data1: u8, data2: u8) {
            self.events.push(vec![status, data1, data2]);
        }

        fn send_2(&mut self, status: u8, data1: u8) {
            self.events.push(vec![status, data1]);
        }
    }

    #[test]
    fn port_classification_prioritizes_loopback_over_gs_wavetable() {
        assert_eq!(classify_port_name("loopMIDI Port"), MidiPortKind::Loopback);
        assert_eq!(classify_port_name("Conduct MIDI"), MidiPortKind::Loopback);
        assert_eq!(
            classify_port_name("Microsoft GS Wavetable Synth"),
            MidiPortKind::BuiltinWavetable
        );
        assert_eq!(
            classify_port_name("Focusrite USB MIDI"),
            MidiPortKind::Hardware
        );
    }

    #[test]
    fn midi_engine_diffs_notes_strums_and_sends_cc123_on_panic() {
        let mut midi = MidiOutEngine::new();
        midi.attach_sink(Some(MockMidiSink::default()));
        let t0 = Instant::now();

        // Sustained preset (0 = Warm Synth): shared note 60 is NOT re-triggered
        midi.set_preset(0);
        midi.set_chord(&[60, 64, 67], 82, t0);
        midi.set_chord(&[57, 60, 64], 82, t0);

        // Plucked preset (1 = Electric Piano): low note fires now, upper notes strum at +24ms/+48ms
        midi.set_preset(1);
        midi.set_chord(&[48, 60, 64], 82, t0);
        assert!(midi.has_pending_strum());
        midi.tick_strum(t0 + Duration::from_millis(60));
        assert!(!midi.has_pending_strum());

        // CCs + Lead + Pitch bend + Panic (CC 123)
        midi.set_volume(0.75);
        midi.set_filter(0.50);
        midi.set_lead_note(72, 96);
        midi.set_expression(0.85);
        midi.set_vibrato(0.30);
        midi.set_pitch_bend(0.50);
        midi.set_lead_note(-1, 0);
        midi.all_notes_off();

        let sink = midi.sink.as_ref().expect("sink present");
        assert!(
            sink.events.iter().any(|e| e.as_slice() == [0xB0, 123, 0]),
            "expected CC 123 All Notes Off on panic"
        );
    }
}
