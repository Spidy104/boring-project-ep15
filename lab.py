"""
DSP Stress Test Laboratory

This script demonstrates the complete signal processing chain:
1. Generate Chirp (frequency sweep)
2. Apply Multipath Delay (echo/reflections)
3. Apply Quantization (ADC bit-crushing)
4. Apply AGC (dynamic range compression)
5. Analyze with STFT (time-frequency analysis)

Goal: Observe how real-world impairments affect signal quality
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from src.engine import (
    multipath_delay,
    linear_quantization,
    dynamic_range_compressor,
    calculate_snr
)
from src.analysis import compute_stft, generate_chirp

PICS_DIR = "pics"
os.makedirs(PICS_DIR, exist_ok=True)


def stress_test_signal_chain():
    """
    Complete stress test: Chirp → Echo → Bit-Crusher → AGC → STFT
    """
    
    print("=" * 70)
    print("DSP STRESS TEST - Signal Processing Chain")
    print("=" * 70)
    print()
    
    sample_rate = 10000
    duration = 2.0
    
    print("Step 1: Generating Clean Chirp Signal (100 Hz → 1000 Hz)")
    print("-" * 70)
    t, original_signal = generate_chirp(duration, sample_rate, f0=100, f1=1000)
    print(f"  Signal length: {len(original_signal)} samples")
    print(f"  Duration: {duration} seconds")
    print(f"  Peak amplitude: {np.max(np.abs(original_signal)):.3f}")
    print()
    
    print("Step 2: Applying Multipath Delay (Echo)")
    print("-" * 70)
    delay_ms = 5
    attenuation = 0.6
    signal_after_echo = multipath_delay(
        original_signal,
        sample_rate=sample_rate,
        delay_seconds=delay_ms / 1000,
        attenuation=attenuation
    )
    echo_distortion = np.mean((original_signal - signal_after_echo) ** 2)
    print(f"  Delay: {delay_ms} ms")
    print(f"  Echo strength: {attenuation * 100:.0f}%")
    print(f"  Distortion added: {echo_distortion:.6f}")
    print()
    
    print("Step 3: Applying Quantization (ADC Bit-Crushing)")
    print("-" * 70)
    bit_depth = 6
    signal_after_quant, quant_noise = linear_quantization(
        signal_after_echo,
        bit_depth=bit_depth
    )
    snr_quant = calculate_snr(signal_after_echo, quant_noise)
    print(f"  Bit depth: {bit_depth} bits ({2**bit_depth} levels)")
    print(f"  Quantization SNR: {snr_quant:.2f} dB")
    print(f"  Theoretical SNR: {6.02 * bit_depth + 1.76:.2f} dB")
    print()
    
    print("Step 4: Applying AGC (Dynamic Range Compression)")
    print("-" * 70)
    threshold = 0.5
    ratio = 4.0
    signal_after_agc, gain = dynamic_range_compressor(
        signal_after_quant,
        threshold=threshold,
        ratio=ratio,
        knee_width=0.1,
        use_soft_knee=True
    )
    compressed_samples = np.sum(gain < 1.0)
    compression_pct = (compressed_samples / len(gain)) * 100
    print(f"  Threshold: {threshold}")
    print(f"  Ratio: {ratio}:1")
    print(f"  Samples compressed: {compressed_samples}/{len(gain)} ({compression_pct:.1f}%)")
    print(f"  Peak reduction: {20 * np.log10(np.min(gain)):.2f} dB")
    print()
    
    print("Step 5: Computing STFT (Time-Frequency Analysis)")
    print("-" * 70)
    freq_orig, time_orig, stft_orig = compute_stft(original_signal, sample_rate, nperseg=512)
    freq_final, time_final, stft_final = compute_stft(signal_after_agc, sample_rate, nperseg=512)
    print(f"  STFT shape: {stft_final.shape} (frequency × time)")
    print(f"  Frequency bins: {len(freq_final)}")
    print(f"  Time bins: {len(time_final)}")
    print()
    
    print("=" * 70)
    print("GENERATING COMPARISON PLOTS")
    print("=" * 70)
    print()
    
    fig = plt.figure(figsize=(16, 12))
    
    ax1 = plt.subplot(4, 2, 1)
    ax1.plot(t[:1000], original_signal[:1000], 'b-', linewidth=1)
    ax1.set_title('1. Original Chirp Signal (Clean)', fontweight='bold')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.grid(True, alpha=0.3)
    
    ax2 = plt.subplot(4, 2, 2)
    stft_db_orig = 20 * np.log10(stft_orig + 1e-10)
    mesh = ax2.pcolormesh(time_orig, freq_orig, stft_db_orig, shading='gouraud', cmap='viridis')
    ax2.set_title('STFT: Original (Diagonal Line)', fontweight='bold')
    ax2.set_ylabel('Frequency (Hz)')
    ax2.set_xlabel('Time (s)')
    plt.colorbar(mesh, ax=ax2, label='dB')
    
    ax3 = plt.subplot(4, 2, 3)
    ax3.plot(t[:1000], signal_after_echo[:1000], 'g-', linewidth=1)
    ax3.set_title(f'2. After Multipath ({delay_ms}ms echo)', fontweight='bold')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Amplitude')
    ax3.grid(True, alpha=0.3)
    
    ax4 = plt.subplot(4, 2, 4)
    ax4.plot(t[:1000], signal_after_quant[:1000], 'orange', linewidth=1)
    ax4.set_title(f'3. After Quantization ({bit_depth}-bit, SNR={snr_quant:.1f}dB)', fontweight='bold')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Amplitude')
    ax4.grid(True, alpha=0.3)
    
    ax5 = plt.subplot(4, 2, 5)
    ax5.plot(t[:1000], signal_after_agc[:1000], 'r-', linewidth=1)
    ax5.set_title(f'4. After AGC (Ratio {ratio}:1, {compression_pct:.1f}% compressed)', fontweight='bold')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Amplitude')
    ax5.grid(True, alpha=0.3)
    
    ax6 = plt.subplot(4, 2, 6)
    stft_db_final = 20 * np.log10(stft_final + 1e-10)
    mesh = ax6.pcolormesh(time_final, freq_final, stft_db_final, shading='gouraud', cmap='viridis')
    ax6.set_title('STFT: Final "Destroyed" Signal', fontweight='bold', color='red')
    ax6.set_ylabel('Frequency (Hz)')
    ax6.set_xlabel('Time (s)')
    plt.colorbar(mesh, ax=ax6, label='dB')
    
    ax7 = plt.subplot(4, 2, 7)
    ax7.plot(t, original_signal, 'b-', alpha=0.5, label='Original', linewidth=0.5)
    ax7.plot(t, signal_after_agc, 'r-', alpha=0.7, label='Final', linewidth=0.5)
    ax7.set_title('5. Overlay: Original vs Final', fontweight='bold')
    ax7.set_xlabel('Time (s)')
    ax7.set_ylabel('Amplitude')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    ax8 = plt.subplot(4, 2, 8)
    difference = original_signal - signal_after_agc
    ax8.plot(t, difference, 'purple', linewidth=0.5)
    ax8.set_title('6. Difference (Accumulated Distortion)', fontweight='bold')
    ax8.set_xlabel('Time (s)')
    ax8.set_ylabel('Error')
    ax8.grid(True, alpha=0.3)
    total_distortion = np.sqrt(np.mean(difference ** 2))
    ax8.text(0.5, 0.95, f'RMS Error: {total_distortion:.4f}', 
             transform=ax8.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('DSP STRESS TEST: Complete Signal Processing Chain\n' +
                 'Chirp → Multipath → Quantization → AGC → STFT Analysis',
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    plt.savefig(f'{PICS_DIR}/stress_test_complete.png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {PICS_DIR}/stress_test_complete.png")
    plt.close(fig)
    
    print()
    print("=" * 70)
    print("STRESS TEST SUMMARY")
    print("=" * 70)
    print(f"Original Signal Peak:     {np.max(np.abs(original_signal)):.4f}")
    print(f"Final Signal Peak:        {np.max(np.abs(signal_after_agc)):.4f}")
    print(f"Total RMS Distortion:     {total_distortion:.4f}")
    print(f"Signal Degradation:       {(total_distortion / np.max(np.abs(original_signal))) * 100:.2f}%")
    print()
    print("Impairments Applied:")
    print(f"  1. Multipath:     {delay_ms}ms delay, {attenuation*100:.0f}% echo")
    print(f"  2. Quantization:  {bit_depth}-bit ADC (SNR: {snr_quant:.1f} dB)")
    print(f"  3. AGC:           {ratio}:1 compression, {compression_pct:.1f}% affected")
    print()
    print("✓ Stress test complete! The signal survived all impairments.")
    print(f"  Check '{PICS_DIR}/stress_test_complete.png' to see the destruction.")
    print("=" * 70)


if __name__ == "__main__":
    stress_test_signal_chain()
