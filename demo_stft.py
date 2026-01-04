"""
STFT Demonstration Script

Generates spectrograms to visually verify STFT functionality:
1. Linear Chirp - diagonal line from bottom-left to top-right
2. Pure Tone - horizontal line at constant frequency
3. Multi-tone Signal - multiple horizontal lines
4. Frequency Hopping - step pattern
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from src.analysis import compute_stft, plot_spectrogram, generate_chirp

PICS_DIR = "pics"
os.makedirs(PICS_DIR, exist_ok=True)


def demo_linear_chirp():
    """Demonstrate chirp creating diagonal line in spectrogram"""
    print("Generating Linear Chirp Spectrogram...")
    
    sample_rate = 10000
    duration = 2.0
    
    t, chirp = generate_chirp(duration, sample_rate, f0=100, f1=1000, method='linear')
    frequencies, times, spectrogram = compute_stft(chirp, sample_rate, nperseg=512)
    
    save_path = f"{PICS_DIR}/stft_chirp_linear.png"
    fig = plot_spectrogram(
        frequencies, times, spectrogram,
        title="Linear Chirp: 100 Hz → 1000 Hz\n(Diagonal line proves time-frequency tracking works)",
        save_path=save_path,
        show=False
    )
    plt.close(fig)
    print(f"  ✓ Saved: {save_path}")


def demo_pure_tone():
    """Demonstrate pure tone creating horizontal line"""
    print("Generating Pure Tone Spectrogram...")
    
    sample_rate = 10000
    duration = 2.0
    freq = 440
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    signal = np.sin(2 * np.pi * freq * t)
    frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=512)
    
    save_path = f"{PICS_DIR}/stft_pure_tone.png"
    fig = plot_spectrogram(
        frequencies, times, spectrogram,
        title=f"Pure Tone at {freq} Hz\n(Horizontal line at constant frequency)",
        save_path=save_path,
        show=False
    )
    plt.close(fig)
    print(f"  ✓ Saved: {save_path}")


def demo_multi_tone():
    """Demonstrate multiple tones (OFDM-like)"""
    print("Generating Multi-Tone Spectrogram (OFDM-like)...")
    
    sample_rate = 10000
    duration = 2.0
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    subcarriers = [200, 400, 600, 800]
    signal = sum(np.sin(2 * np.pi * f * t) for f in subcarriers) / len(subcarriers)
    frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=512)
    
    save_path = f"{PICS_DIR}/stft_multi_tone.png"
    fig = plot_spectrogram(
        frequencies, times, spectrogram,
        title=f"OFDM-like Multi-Carrier Signal\nSubcarriers at {subcarriers} Hz",
        save_path=save_path,
        show=False
    )
    plt.close(fig)
    print(f"  ✓ Saved: {save_path}")


def demo_frequency_hopping():
    """Demonstrate frequency hopping (step pattern)"""
    print("Generating Frequency Hopping Spectrogram...")
    
    sample_rate = 10000
    duration = 2.0
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    signal = np.zeros_like(t)
    hop_duration = duration / 4
    freqs = [200, 500, 800, 350]
    
    for i, freq in enumerate(freqs):
        start_idx = int(i * hop_duration * sample_rate)
        end_idx = int((i + 1) * hop_duration * sample_rate)
        signal[start_idx:end_idx] = np.sin(2 * np.pi * freq * t[start_idx:end_idx])
    
    frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=512)
    
    save_path = f"{PICS_DIR}/stft_frequency_hopping.png"
    fig = plot_spectrogram(
        frequencies, times, spectrogram,
        title=f"Frequency Hopping Pattern\nHops: {freqs} Hz (simulates radar/WiFi channel hopping)",
        save_path=save_path,
        show=False
    )
    plt.close(fig)
    print(f"  ✓ Saved: {save_path}")


def demo_radar_doppler():
    """Demonstrate radar Doppler shift"""
    print("Generating Radar Doppler Shift Spectrogram...")
    
    sample_rate = 10000
    duration = 2.0
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    carrier = 1000
    doppler_rate = 200
    
    instantaneous_freq = carrier + doppler_rate * (t / duration)
    phase = 2 * np.pi * np.cumsum(instantaneous_freq) / sample_rate
    signal = np.sin(phase)
    
    frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=512)
    
    save_path = f"{PICS_DIR}/stft_radar_doppler.png"
    fig = plot_spectrogram(
        frequencies, times, spectrogram,
        title=f"Radar Doppler Shift: {carrier} Hz → {carrier + doppler_rate} Hz\n(Simulates moving vehicle detection)",
        save_path=save_path,
        show=False
    )
    plt.close(fig)
    print(f"  ✓ Saved: {save_path}")


def demo_window_comparison():
    """Compare different window functions"""
    print("Generating Window Function Comparison...")
    
    sample_rate = 10000
    duration = 1.0
    
    t, chirp = generate_chirp(duration, sample_rate, f0=100, f1=800, method='linear')
    windows = ['hann', 'hamming', 'blackman']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, window in enumerate(windows):
        frequencies, times, spectrogram = compute_stft(
            chirp, sample_rate, window=window, nperseg=512
        )
        spectrogram_db = 20 * np.log10(spectrogram + 1e-10)
        
        mesh = axes[idx].pcolormesh(
            times, frequencies, spectrogram_db,
            shading='gouraud', cmap='viridis'
        )
        axes[idx].set_ylabel('Frequency (Hz)')
        axes[idx].set_xlabel('Time (s)')
        axes[idx].set_title(f'{window.capitalize()} Window')
        plt.colorbar(mesh, ax=axes[idx], label='Magnitude (dB)')
    
    fig.suptitle('Window Function Comparison on Linear Chirp\n(All reduce spectral leakage)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = f"{PICS_DIR}/stft_window_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ Saved: {save_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("STFT Demonstration - Generating Spectrograms")
    print("=" * 60)
    print()
    
    demo_linear_chirp()
    demo_pure_tone()
    demo_multi_tone()
    demo_frequency_hopping()
    demo_radar_doppler()
    demo_window_comparison()
    
    print()
    print("=" * 60)
    print("✓ All spectrograms generated successfully!")
    print("=" * 60)
