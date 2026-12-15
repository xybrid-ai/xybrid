/**
 * wrapper.h — umbrella header for bindgen.
 *
 * transcribe.cpp's public surface is plain C behind `extern "C"` and never
 * includes a ggml header, so this only gives bindgen one stable entry point.
 * `transcribe/extensions.h` is the generic ABI (`transcribe.h`) plus every
 * family extension header (Parakeet and Moonshine streaming, VAD, turn
 * detection, diarization, language ID, ...). Upstream's own Rust bindings are
 * generated from the same header.
 */

#ifndef XYBRID_TRANSCRIBE_CPP_SYS_WRAPPER_H
#define XYBRID_TRANSCRIBE_CPP_SYS_WRAPPER_H

#include "transcribe/extensions.h"

#endif /* XYBRID_TRANSCRIBE_CPP_SYS_WRAPPER_H */
