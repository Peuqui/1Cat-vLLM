// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Command line arguments of the realtime audio bridge.

use std::path::PathBuf;

use clap::Args;

/// Optional native GPU AudioTower & external ASR/TTS bridge CLI flags for `onecat serve`.
#[derive(Args, Debug, Clone)]
pub(crate) struct AudioCliArgs {
    /// Optional external ASR bridge URL for `/v1/realtime` audio transcription (OpenAI `/v1/audio/transcriptions`).
    #[arg(long)]
    pub(crate) audio_asr_url: Option<String>,
    /// Optional external TTS bridge URL for `/v1/realtime` audio output (OpenAI `/v1/audio/speech`).
    #[arg(long)]
    pub(crate) audio_tts_url: Option<String>,
    /// Local Whisper encoder/decoder checkpoint directory for native GPU `AudioTower`.
    #[arg(long)]
    pub(crate) audio_whisper_dir: Option<PathBuf>,
    /// Local Ultravox audio-to-LLM projector checkpoint directory for native GPU `AudioTower`.
    #[arg(long)]
    pub(crate) audio_projector_dir: Option<PathBuf>,
    /// CUDA device ordinal for the dedicated GPU `AudioTower` worker (default: last engine device).
    #[arg(long)]
    pub(crate) audio_device: Option<i32>,
}

impl AudioCliArgs {
    pub(crate) fn into_bridge_config(self) -> onecat_serve::realtime_audio::AudioBridgeConfig {
        onecat_serve::realtime_audio::AudioBridgeConfig {
            asr_url: self.audio_asr_url.filter(|s| !s.trim().is_empty()),
            tts_url: self.audio_tts_url.filter(|s| !s.trim().is_empty()),
            whisper_dir: self.audio_whisper_dir,
            projector_dir: self.audio_projector_dir,
            audio_device_id: self.audio_device,
        }
    }
}
