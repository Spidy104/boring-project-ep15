import numpy as np
import pytest
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.analysis import (
    compute_stft, 
    plot_spectrogram, 
    generate_chirp, 
    analyze_signal_stft
)


class TestComputeSTFT:
    
    def test_stft_output_shapes(self):
        """STFT should return correctly shaped arrays"""
        sample_rate = 1000
        duration = 1.0
        signal = np.sin(2 * np.pi * 100 * np.linspace(0, duration, int(sample_rate * duration)))
        
        frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=256)
        
        assert len(frequencies) == 256 // 2 + 1
        assert len(times) > 0
        assert spectrogram.shape == (len(frequencies), len(times))
    
    def test_stft_pure_tone(self):
        """STFT of pure tone should show single frequency"""
        sample_rate = 1000
        duration = 1.0
        freq = 100
        t = np.linspace(0, duration, int(sample_rate * duration))
        signal = np.sin(2 * np.pi * freq * t)
        
        frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=256)
        
        peak_freq_idx = np.argmax(np.mean(spectrogram, axis=1))
        detected_freq = frequencies[peak_freq_idx]
        
        assert abs(detected_freq - freq) < 10
    
    def test_stft_window_functions(self):
        """Test different window functions"""
        signal = np.random.randn(1000)
        sample_rate = 1000
        
        for window in ['hann', 'hamming', 'blackman']:
            frequencies, times, spectrogram = compute_stft(
                signal, sample_rate, window=window, nperseg=256
            )
            assert spectrogram.shape[0] > 0
            assert spectrogram.shape[1] > 0
    
    def test_stft_overlap(self):
        """Test different overlap settings"""
        signal = np.random.randn(1000)
        sample_rate = 1000
        
        _, times_50, _ = compute_stft(signal, sample_rate, nperseg=256, noverlap=128)
        _, times_75, _ = compute_stft(signal, sample_rate, nperseg=256, noverlap=192)
        
        assert len(times_75) > len(times_50)


class TestGenerateChirp:
    
    def test_chirp_generation(self):
        """Chirp should be generated with correct length"""
        duration = 1.0
        sample_rate = 1000
        
        t, chirp = generate_chirp(duration, sample_rate, f0=10, f1=100)
        
        assert len(t) == int(sample_rate * duration)
        assert len(chirp) == len(t)
    
    def test_chirp_frequency_sweep(self):
        """Chirp should sweep from f0 to f1"""
        duration = 1.0
        sample_rate = 10000
        f0 = 100
        f1 = 500
        
        t, chirp = generate_chirp(duration, sample_rate, f0=f0, f1=f1)
        
        frequencies, times, spectrogram = compute_stft(chirp, sample_rate, nperseg=512)
        
        peak_freqs = frequencies[np.argmax(spectrogram, axis=0)]
        
        assert peak_freqs[0] < peak_freqs[-1]
        assert abs(peak_freqs[0] - f0) < 50
        assert abs(peak_freqs[-1] - f1) < 100
    
    def test_chirp_methods(self):
        """Test different chirp methods"""
        duration = 0.5
        sample_rate = 1000
        
        for method in ['linear', 'quadratic', 'logarithmic', 'hyperbolic']:
            t, chirp = generate_chirp(duration, sample_rate, f0=10, f1=100, method=method)
            assert len(chirp) > 0


class TestPlotSpectrogram:
    
    def test_plot_creation(self):
        """Spectrogram plot should be created without errors"""
        sample_rate = 1000
        t, chirp = generate_chirp(1.0, sample_rate, f0=50, f1=200)
        
        frequencies, times, spectrogram = compute_stft(chirp, sample_rate, nperseg=256)
        
        fig = plot_spectrogram(
            frequencies, times, spectrogram,
            title="Test Spectrogram",
            show=False
        )
        
        assert fig is not None
        
        plt.close(fig)
    
    def test_plot_save(self, tmp_path):
        """Spectrogram should be saved to file"""
        sample_rate = 1000
        signal = np.random.randn(1000)
        
        frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=256)
        
        save_path = tmp_path / "test_spectrogram.png"
        fig = plot_spectrogram(
            frequencies, times, spectrogram,
            save_path=str(save_path),
            show=False
        )
        
        assert save_path.exists()
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestAnalyzeSignalSTFT:
    
    def test_analysis_keys(self):
        """Analysis should return all expected keys"""
        signal = np.random.randn(1000)
        sample_rate = 1000
        
        result = analyze_signal_stft(signal, sample_rate, nperseg=256)
        
        expected_keys = {
            'frequencies', 'times', 'spectrogram',
            'peak_frequency_vs_time', 'spectral_centroid_vs_time'
        }
        assert set(result.keys()) == expected_keys
    
    def test_peak_frequency_tracking(self):
        """Peak frequency should track chirp"""
        sample_rate = 10000
        t, chirp = generate_chirp(1.0, sample_rate, f0=100, f1=500)
        
        result = analyze_signal_stft(chirp, sample_rate, nperseg=512)
        
        peak_freqs = result['peak_frequency_vs_time']
        
        assert peak_freqs[0] < peak_freqs[-1]
        assert np.all(np.diff(peak_freqs) >= -10)


class TestRealWorldScenarios:
    
    def test_radar_doppler_detection(self):
        """Simulate radar detecting moving vehicle"""
        sample_rate = 10000
        duration = 2.0
        
        carrier_freq = 1000
        doppler_shift = 50
        
        t = np.linspace(0, duration, int(sample_rate * duration))
        signal = np.sin(2 * np.pi * (carrier_freq + doppler_shift * t / duration) * t)
        
        result = analyze_signal_stft(signal, sample_rate, nperseg=512)
        
        assert result['spectrogram'].shape[0] > 0
        assert result['spectrogram'].shape[1] > 0
    
    def test_ofdm_subcarrier_tracking(self):
        """Track OFDM subcarriers over time"""
        sample_rate = 10000
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        subcarriers = [100, 200, 300, 400]
        signal = sum(np.sin(2 * np.pi * f * t) for f in subcarriers)
        
        frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=512)
        
        avg_spectrum = np.mean(spectrogram, axis=1)
        peaks = []
        for i in range(1, len(avg_spectrum) - 1):
            if avg_spectrum[i] > avg_spectrum[i-1] and avg_spectrum[i] > avg_spectrum[i+1]:
                peaks.append(frequencies[i])
        
        assert len(peaks) >= 3
    
    def test_chirp_diagonal_line(self):
        """Chirp should create diagonal line in spectrogram"""
        sample_rate = 10000
        t, chirp = generate_chirp(1.0, sample_rate, f0=100, f1=1000, method='linear')
        
        frequencies, times, spectrogram = compute_stft(chirp, sample_rate, nperseg=512)
        
        peak_freq_indices = np.argmax(spectrogram, axis=0)
        peak_frequencies = frequencies[peak_freq_indices]
        
        correlation = np.corrcoef(times, peak_frequencies)[0, 1]
        
        assert correlation > 0.9
    
    def test_time_varying_channel(self):
        """Simulate time-varying wireless channel"""
        sample_rate = 10000
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        signal = np.sin(2 * np.pi * 500 * t)
        fading = 1 + 0.5 * np.sin(2 * np.pi * 2 * t)
        received = signal * fading
        
        result = analyze_signal_stft(received, sample_rate, nperseg=512)
        
        assert result['spectrogram'].shape[1] > 1


class TestEdgeCases:
    
    def test_very_short_signal(self):
        """Handle very short signals"""
        signal = np.random.randn(100)
        sample_rate = 1000
        
        frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=64)
        
        assert len(frequencies) > 0
        assert len(times) > 0
    
    def test_dc_signal(self):
        """Handle DC (constant) signal"""
        signal = np.ones(1000)
        sample_rate = 1000
        
        frequencies, times, spectrogram = compute_stft(signal, sample_rate, nperseg=256)
        
        assert spectrogram[0, :].max() > spectrogram[1:, :].max()
    
    def test_nyquist_frequency(self):
        """Frequency range should not exceed Nyquist"""
        signal = np.random.randn(1000)
        sample_rate = 1000
        
        frequencies, _, _ = compute_stft(signal, sample_rate, nperseg=256)
        
        assert frequencies.max() <= sample_rate / 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
