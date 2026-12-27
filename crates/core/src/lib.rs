// SPDX-License-Identifier: Apache-2.0
//! agent-video core: turn a video into VLM-readable grid images.
//!
//! The media kernel — decode, sample, score, compose, output — with no
//! server and no network code of its own: a URL given as input goes to libav.
//! One piece of policy lives here deliberately: the tuning-profile table in
//! [`config`], because the harness predicts grid budgets through the same
//! table the pipeline resolves against — splitting them would let prediction
//! and execution drift. The CLI argument surface is opt-in via the `clap`
//! feature.
//!
//! Public surface: [`pipeline`] to run, [`config`] to configure,
//! [`media`]/[`probe`] to inspect, [`wire`] as the output contract,
//! [`subtitle`] as the SRT contract (every SRT the workspace writes must
//! parse back here), [`event`] for observability, and
//! [`source`]/[`types`]/[`error`] as shared vocabulary.

pub mod config;
pub mod error;
pub mod event;
pub mod media;
pub mod pipeline;
pub mod probe;
pub mod source;
pub mod subtitle;
pub mod types;
pub mod wire;

mod compose;
mod dedup;
mod layout;
mod sample;
mod score;
