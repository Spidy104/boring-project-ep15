import numpy as np


def dynamic_range_compressor(
    signal: np.ndarray,
    threshold: float = 0.5,
    ratio: float = 4.0,
    knee_width: float = 0.1,
    use_soft_knee: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply dynamic range compression (AGC) to an input signal.
    
    Algorithm Steps:
    1. Level Detection: Calculate absolute value of each sample
    2. Threshold Comparison: Identify samples exceeding threshold
    3. Excess Calculation: Compute how much signal exceeds threshold
    4. Ratio Application: Apply compression ratio (e.g., 4:1)
    5. Soft Knee: Smooth transition to avoid harsh "corners"
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal (complex or real)
    threshold : float
        Compression threshold. Signals below pass through unchanged.
    ratio : float
        Compression ratio. 4:1 means 4 units above threshold becomes 1 unit.
    knee_width : float
        Soft knee region width. 0 = hard knee, larger = smoother.
    use_soft_knee : bool
        Enable soft knee for smooth transitions.
    
    Returns
    -------
    compressed_signal : np.ndarray
        Compressed output signal
    gain_reduction : np.ndarray
        Gain reduction applied (linear, ≤ 1.0)
    """
    
    if np.iscomplexobj(signal):
        level = np.abs(signal)
    else:
        level = np.abs(signal)
    
    gain = np.ones_like(level, dtype=np.float64)
    
    if use_soft_knee and knee_width > 0:
        knee_start = threshold - knee_width / 2
        knee_end = threshold + knee_width / 2
        
        in_knee = (level >= knee_start) & (level <= knee_end)
        above_knee = level > knee_end
        
        if np.any(in_knee):
            knee_position = (level[in_knee] - knee_start) / knee_width
            knee_gain = 1.0 - (1.0 - 1.0/ratio) * knee_position**2
            excess = level[in_knee] - knee_start
            compressed_excess = excess * knee_gain
            compressed_level_knee = knee_start + compressed_excess
            gain[in_knee] = compressed_level_knee / level[in_knee]
        
        if np.any(above_knee):
            excess = level[above_knee] - threshold
            compressed_excess = excess / ratio
            compressed_level = threshold + compressed_excess
            gain[above_knee] = compressed_level / level[above_knee]
    
    else:
        above_threshold = level > threshold
        
        if np.any(above_threshold):
            excess = level[above_threshold] - threshold
            compressed_excess = excess / ratio
            compressed_level = threshold + compressed_excess
            gain[above_threshold] = compressed_level / level[above_threshold]
    
    compressed_signal = signal * gain
    
    return compressed_signal, gain


def analyze_compression(
    original: np.ndarray,
    compressed: np.ndarray,
    gain: np.ndarray
) -> dict:
    """
    Analyze compression results and return statistics.
    
    Returns
    -------
    dict with keys: peak_reduction_db, avg_reduction_db, original_peak,
    compressed_peak, compression_percentage, samples_compressed, total_samples
    """
    
    original_level = np.abs(original)
    compressed_level = np.abs(compressed)
    compressed_samples = gain < 1.0
    compression_percentage = np.sum(compressed_samples) / len(gain) * 100
    gain_db = 20 * np.log10(gain + 1e-10)
    
    return {
        'peak_reduction_db': np.min(gain_db),
        'avg_reduction_db': np.mean(gain_db[compressed_samples]) if np.any(compressed_samples) else 0.0,
        'original_peak': np.max(original_level),
        'compressed_peak': np.max(compressed_level),
        'compression_percentage': compression_percentage,
        'samples_compressed': np.sum(compressed_samples),
        'total_samples': len(gain)
    }


def db_to_linear(db: float) -> float:
    """Convert decibels to linear amplitude ratio."""
    return 10 ** (db / 20)


def linear_to_db(linear: float) -> float:
    """Convert linear amplitude ratio to decibels."""
    return 20 * np.log10(linear + 1e-10)


def linear_quantization(
    signal: np.ndarray,
    bit_depth: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply linear quantization (bit-crushing) to simulate ADC conversion.
    
    This simulates the quantization noise floor of an Analog-to-Digital Converter.
    Too few bits results in poor Signal-to-Noise Ratio (SNR) and data corruption.
    
    Algorithm Steps:
    1. Input: Floating-point signal between -1.0 and 1.0
    2. Scaling: Multiply by number of quantization levels (2^bit_depth)
    3. Trimming: Round to nearest integer (destroys decimal precision)
    4. Inverse Scaling: Divide back to original range
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal (should be normalized between -1.0 and 1.0)
    bit_depth : int
        Number of bits for quantization (e.g., 4, 8, 12, 16)
        4 bits = 16 levels, 8 bits = 256 levels, etc.
    
    Returns
    -------
    quantized_signal : np.ndarray
        Quantized output signal (staircase waveform)
    quantization_noise : np.ndarray
        Difference between original and quantized (quantization error)
    
    Notes
    -----
    The quantization noise appears as a flat white noise floor in the spectrum.
    SNR improves by ~6 dB per bit (SNR ≈ 6.02 * bit_depth + 1.76 dB).
    
    Real-World Application:
    - ADCs in 5G/WiFi receivers typically use 12-14 bits
    - Lower bit depth = lower cost but higher noise floor
    - Trade-off between hardware complexity and signal quality
    """
    
    levels = 2 ** bit_depth
    max_value = levels // 2 - 1
    
    quantized = np.round(signal * max_value) / max_value
    quantized = np.clip(quantized, -1.0, 1.0)
    
    quantization_noise = signal - quantized
    
    return quantized, quantization_noise


def calculate_snr(
    signal: np.ndarray,
    noise: np.ndarray
) -> float:
    """
    Calculate Signal-to-Noise Ratio in dB.
    
    Parameters
    ----------
    signal : np.ndarray
        Original signal
    noise : np.ndarray
        Noise or error signal
    
    Returns
    -------
    snr_db : float
        Signal-to-Noise Ratio in decibels
    """
    
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    
    if noise_power == 0:
        return np.inf
    
    snr = signal_power / noise_power
    snr_db = 10 * np.log10(snr)
    
    return snr_db


def multipath_delay(
    signal: np.ndarray,
    sample_rate: float,
    delay_seconds: float,
    attenuation: float = 0.5
) -> np.ndarray:
    """
    Apply multipath delay to simulate radio wave reflections (echo).
    
    This creates Intersymbol Interference (ISI) - the reason OFDM uses
    Cyclic Prefix. When original and echo meet, some frequencies add
    (constructive) and some cancel (destructive), creating spectral notches.
    
    Algorithm Steps:
    1. Calculate delay in samples: N = delay_seconds * sample_rate
    2. Create delayed copy of signal with attenuation
    3. Mix: output[t] = signal[t] + attenuation * signal[t - N]
    4. Result: Spectral notching (comb filter for small delays)
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal
    sample_rate : float
        Sampling rate in Hz (e.g., 44100, 48000)
    delay_seconds : float
        Delay time in seconds (e.g., 0.001 for 1ms)
    attenuation : float
        Echo strength (0.0 to 1.0), typically 0.3-0.7
        0.5 means echo is half the strength of original
    
    Returns
    -------
    output : np.ndarray
        Signal with multipath delay applied
    
    Notes
    -----
    Small delays (1ms) create comb filter - periodic notches in spectrum.
    Notch spacing = 1 / delay_seconds Hz.
    
    Real-World Application:
    - Urban environments: signals bounce off buildings
    - Indoor WiFi: reflections from walls, furniture
    - Cyclic Prefix in OFDM protects against ISI from multipath
    """
    
    delay_samples = int(delay_seconds * sample_rate)
    
    if delay_samples <= 0:
        return signal.copy()
    
    delayed_signal = np.pad(signal, (delay_samples, 0), mode='constant')[:-delay_samples]
    
    output = signal + attenuation * delayed_signal
    
    return output


def multipath_delay_multi(
    signal: np.ndarray,
    sample_rate: float,
    delays_seconds: list[float],
    attenuations: list[float]
) -> np.ndarray:
    """
    Apply multiple multipath delays (multiple reflections).
    
    Simulates realistic environments with multiple reflection paths.
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal
    sample_rate : float
        Sampling rate in Hz
    delays_seconds : list[float]
        List of delay times in seconds
    attenuations : list[float]
        List of attenuation factors (same length as delays)
    
    Returns
    -------
    output : np.ndarray
        Signal with multiple multipath delays applied
    """
    
    if len(delays_seconds) != len(attenuations):
        raise ValueError("delays_seconds and attenuations must have same length")
    
    output = signal.copy()
    
    for delay, atten in zip(delays_seconds, attenuations):
        delay_samples = int(delay * sample_rate)
        
        if delay_samples > 0:
            delayed = np.pad(signal, (delay_samples, 0), mode='constant')[:-delay_samples]
            output = output + atten * delayed
    
    return output


