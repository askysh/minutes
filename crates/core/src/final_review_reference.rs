//! The mixer of v0.34.2, copied without a change, as the reference of `final_review_tests`.
use super::super::*;

#[derive(Default)]
pub(super) struct PendingSourceSlots {
    pub(super) last: Option<u64>,
    pub(super) samples: BTreeMap<u64, Vec<f32>>,
}

impl PendingSourceSlots {
    pub(super) fn insert(&mut self, slot: u64, samples: Vec<f32>) {
        self.last = self.last.max(Some(slot));
        self.samples.insert(slot, samples);
    }
}

#[derive(Default)]
pub(super) struct DualSourceSlots {
    pub(super) slot_base: u64,
    pub(super) next_slot: Option<u64>,
    pub(super) voice: PendingSourceSlots,
    pub(super) system: PendingSourceSlots,
}

impl DualSourceSlots {
    pub(super) fn queue_voice(&mut self, mut chunk: AudioChunk, mic_muted: bool) {
        // Muting preserves the slot and frame count of voice audio.
        if mic_muted {
            chunk.samples.fill(0.0);
        }
        let slot = dual_source_slot_for_chunk(self.slot_base, &chunk);
        self.next_slot.get_or_insert(slot);
        self.voice.insert(slot, chunk.samples);
    }

    pub(super) fn queue_system(&mut self, chunk: AudioChunk) {
        let slot = dual_source_slot_for_chunk(self.slot_base, &chunk);
        self.next_slot.get_or_insert(slot);
        self.system.insert(slot, chunk.samples);
    }

    pub(super) fn last_slot(&self) -> Option<u64> {
        self.voice.last.max(self.system.last)
    }

    pub(super) fn safe_slot(&self) -> Option<u64> {
        // Let both sources reach a slot before padding missing audio.
        Some(self.voice.last?.min(self.system.last?).saturating_sub(1))
    }
}
