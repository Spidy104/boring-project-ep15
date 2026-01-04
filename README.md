# Boring Project EP15: DSP Signal Processing Suite

> **"We're back from the exam trenches, and we brought some signal processing chaos with us."**

Welcome back to the Boring Project series! After a brief hiatus (exams happened, coffee was consumed, sleep was sacrificed), we're diving deep into the world of Digital Signal Processing - the invisible wizardry that makes your 5G, WiFi, and radar actually work.

This episode explores the **real-world impairments** that destroy signals and the **algorithms that fight back**. We built everything from scratch, tested it to death (66 tests!), and then created a stress test to watch it all burn together.


## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/

# Run the stress test (the fun part)
python lab.py

# Generate spectrograms
python demo_stft.py
```


## Project Structure

```
boring-project-ep15/
├── src/                    # Core algorithms
│   ├── engine.py           # AGC, Quantization, Multipath
│   └── analysis.py         # STFT, Spectrogram
├── tests/                  # 66 tests
│   ├── test_agc.py
│   ├── test_quantization.py
│   ├── test_multipath.py
│   └── test_stft.py
├── pics/                   # Generated visualizations
├── lab.py                  # Stress test
├── demo_stft.py            # STFT demonstrations
└── README.md
```


## The Algorithms: A Deep Dive

### 1. Dynamic Range Compressor (AGC)

**The Problem**: In the real world, signals vary wildly in amplitude. If a signal is too quiet, it's buried in noise. If it's too loud, it clips the amplifier and creates nasty distortion. Your receiver needs to handle both gracefully.

**The Solution**: Automatic Gain Control compresses loud signals while leaving quiet ones alone.

**How It Works**:

```
For each sample x[n]:
    1. Level Detection       → Find |x[n]|
    2. Threshold Comparison  → Is |x[n]| > T?
    3. Excess Calculation    → excess = |x[n]| - T
    4. Apply Ratio          → output = T + (excess / ratio)
    5. Soft Knee            → Smooth the transition with a curve
```

**The Math**:
- **Hard Knee**: `output = threshold + (input - threshold) / ratio`
- **Soft Knee**: Uses a quadratic curve in the transition region to avoid harsh "corners"

**Real-World Use**: Every 5G and WiFi receiver has AGC. It prevents the ADC from saturating while keeping the signal above the noise floor.

**Key Insight**: A 4:1 ratio means if the signal is 4 dB above threshold, only 1 dB passes through. This "squashes" the peaks without destroying the waveform.


### 2. Linear Quantization (Bit-Crushing)

**The Problem**: Analog signals are continuous, but computers work with discrete values. An ADC (Analog-to-Digital Converter) must approximate infinite precision with a finite number of bits. This creates **quantization noise**.

**The Solution**: We simulate this process to understand the trade-off between bit depth and signal quality.

**How It Works**:

```
1. Input: Signal normalized to [-1.0, +1.0]
2. Scale: Multiply by (2^bits / 2 - 1)
3. Round: Destroy all decimal precision
4. Inverse Scale: Divide back to [-1.0, +1.0]
```

**The Math**:
```
SNR ≈ 6.02 × bit_depth + 1.76 dB
```

This means **every additional bit adds ~6 dB of SNR**:
- 4-bit ADC: ~26 dB SNR (sounds like a robot)
- 8-bit ADC: ~50 dB SNR (acceptable for audio)
- 12-bit ADC: ~74 dB SNR (typical for 5G/WiFi)
- 16-bit ADC: ~98 dB SNR (CD quality)

**Real-World Use**: Your phone's 5G modem uses 12-14 bit ADCs. Fewer bits = cheaper hardware but more noise. It's always a trade-off.

**Key Insight**: The quantization noise appears as a flat "white noise floor" in the spectrum. You can literally see the noise floor rise as you reduce bit depth.


### 3. Multipath Delay (The Echo)

**The Problem**: Radio waves bounce off everything - buildings, walls, people, that pigeon on the windowsill. Your receiver gets multiple copies of the same signal arriving at different times. This creates **Intersymbol Interference (ISI)**.

**The Solution**: We simulate multipath to understand why OFDM uses a **Cyclic Prefix**.

**How It Works**:

```
output[t] = signal[t] + attenuation × signal[t - delay]
```

The original signal interferes with its delayed copies:
- **Constructive Interference**: Signals add up (louder)
- **Destructive Interference**: Signals cancel (silence)

**The Math**: A delay of τ seconds creates spectral nulls (holes) at:
```
f_null = n / τ   (where n = 0, 1, 2, 3, ...)
```

For a 1ms delay, nulls appear at 1kHz, 2kHz, 3kHz... This creates a **comb filter** - the spectrum looks like the teeth of a comb.

**Real-World Use**: 
- Indoor WiFi: Reflections from walls (10-50 ns delays)
- Urban 5G: Reflections from buildings (100 ns - 1 μs delays)
- This is exactly why OFDM uses a Cyclic Prefix - to absorb the ISI

**Key Insight**: Small delays create widely-spaced nulls. Large delays create closely-spaced nulls. The signature of multipath is the comb filter.


### 4. Short-Time Fourier Transform (STFT)

**The Problem**: A regular FFT tells you *what* frequencies exist, but not *when* they occurred. If a frequency shifts over time (like a police siren or a moving car's radar return), the FFT just gives you a smear.

**The Solution**: STFT slices the signal into small windows and computes FFT on each window. This gives you a 2D time-frequency representation (spectrogram).

**How It Works**:

```
1. Windowing: Slice signal into chunks (e.g., 1024 samples)
2. Tapering: Apply window function (Hann/Hamming) to reduce leakage
3. FFT: Compute FFT on the windowed chunk
4. Slide: Move window forward (50% overlap)
5. Stack: Arrange FFT results into a 2D matrix
```

**The Math**: There's a fundamental trade-off:
- **Long windows**: Good frequency resolution, poor time resolution
- **Short windows**: Good time resolution, poor frequency resolution

This is the **Heisenberg Uncertainty Principle** of signal processing. You can't have both.

**Real-World Use**:
- **Radar**: Measure Doppler shift to calculate vehicle speed
- **5G**: Track time-varying channel conditions
- **Speech Recognition**: Convert audio to spectrograms for ML models

**Key Insight**: A chirp (frequency sweep) appears as a **diagonal line** in the spectrogram. This proves your STFT can track frequency changes over time.


## The Stress Test

The crown jewel of this episode. We take a pristine chirp signal and systematically destroy it:

```
Clean Chirp → Multipath → Quantization → AGC → STFT Analysis
```

**Results**:
- Original Peak: 1.0000
- Final Peak: 0.6250
- **Total Degradation: 36.49%**

Despite 5ms echoes, 6-bit quantization, and 4:1 compression, the chirp diagonal line is still visible in the STFT. The signal survives!


## Generated Spectrograms

All saved to `pics/`:

| File | What It Shows |
|------|---------------|
| `stft_chirp_linear.png` | Diagonal line (proves time-frequency tracking) |
| `stft_pure_tone.png` | Horizontal line at 440 Hz |
| `stft_multi_tone.png` | OFDM-like subcarriers |
| `stft_frequency_hopping.png` | Step pattern (channel hopping) |
| `stft_radar_doppler.png` | Moving vehicle simulation |
| `stft_window_comparison.png` | Hann vs Hamming vs Blackman |
| `stress_test_complete.png` | Full destruction pipeline |


## Test Coverage

```
66 tests, 66 passed, 0 failed
```

We test edge cases, mathematical correctness, and real-world scenarios (WiFi, 5G, radar). Yes, we actually wrote tests. We're growing up.


## Dependencies

```
numpy>=1.20.0
scipy>=1.7.0
matplotlib>=3.5.0
pytest>=7.0.0
```


## What's Next?

This episode sets up the receiver-side foundation. Future episodes might explore:
- AWGN (Additive White Gaussian Noise)
- Channel Equalization (undoing multipath)
- Integration with the OFDM transmitter from EP14

But for now, the exams are over. The signals are processed. Life is good.


## License

Do whatever you want with this. It's a boring project after all.

*Boring Project EP15 - Because "exciting project" was already taken.*
