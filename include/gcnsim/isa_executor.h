#pragma once
#include "gcnsim/wavefront.h"
#include "gcnsim/isa_decoder.h"
#include <cstdint>

namespace gcnsim {

void execute_instruction(WavefrontState& wave, const Instruction& inst);
WaveStatus step_wavefront(WavefrontState& wave);
WaveStatus run_wavefront(WavefrontState& wave, uint64_t max_insns);
WaveStatus run_wavefront(WavefrontState& wave);

} // namespace gcnsim
