import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.engine import dynamic_range_compressor, analyze_compression, db_to_linear, linear_to_db


class TestDynamicRangeCompressor:
    
    def test_quiet_signal_unchanged(self):
        """Signals below threshold should pass through unchanged (Gain = 1.0)"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000)) * 0.3
        compressed, gain = dynamic_range_compressor(signal, threshold=0.5, ratio=4.0)
        
        np.testing.assert_array_almost_equal(signal, compressed)
        np.testing.assert_array_almost_equal(gain, np.ones_like(gain))
    
    def test_loud_signal_compressed(self):
        """Signals above threshold should be compressed"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000)) * 1.0
        compressed, gain = dynamic_range_compressor(signal, threshold=0.5, ratio=4.0)
        
        assert np.max(np.abs(compressed)) < np.max(np.abs(signal))
        assert np.min(gain) < 1.0
    
    def test_hard_knee_threshold(self):
        """Hard knee should have sharp transition at threshold"""
        signal = np.linspace(0, 1.0, 1000)
        compressed, gain = dynamic_range_compressor(
            signal, 
            threshold=0.5, 
            ratio=4.0, 
            use_soft_knee=False
        )
        
        below_threshold = signal < 0.5
        assert np.all(gain[below_threshold] == 1.0)
        assert np.all(gain[~below_threshold] < 1.0)
    
    def test_soft_knee_smooth_transition(self):
        """Soft knee should create smooth transition"""
        signal = np.linspace(0, 1.0, 1000)
        compressed, gain = dynamic_range_compressor(
            signal, 
            threshold=0.5, 
            ratio=4.0, 
            knee_width=0.2,
            use_soft_knee=True
        )
        
        knee_start = 0.5 - 0.1
        knee_end = 0.5 + 0.1
        in_knee = (signal >= knee_start) & (signal <= knee_end)
        
        assert np.any(in_knee)
        assert np.all(gain[in_knee] <= 1.0)
        assert np.all(gain[in_knee] > np.min(gain))
    
    def test_compression_ratio(self):
        """Verify compression ratio is applied correctly"""
        threshold = 0.5
        ratio = 4.0
        signal = np.array([0.9])
        
        compressed, gain = dynamic_range_compressor(
            signal, 
            threshold=threshold, 
            ratio=ratio, 
            use_soft_knee=False
        )
        
        excess = 0.9 - threshold
        expected_output = threshold + excess / ratio
        np.testing.assert_almost_equal(compressed[0], expected_output, decimal=5)
    
    def test_complex_signal_phase_preservation(self):
        """Complex signals should preserve phase"""
        t = np.linspace(0, 1, 1000)
        signal = (np.sin(2 * np.pi * 5 * t) + 1j * np.cos(2 * np.pi * 5 * t)) * 1.0
        
        compressed, gain = dynamic_range_compressor(signal, threshold=0.5, ratio=4.0)
        
        original_phase = np.angle(signal)
        compressed_phase = np.angle(compressed)
        
        np.testing.assert_array_almost_equal(original_phase, compressed_phase)
    
    def test_output_shape_matches_input(self):
        """Output should have same shape as input"""
        signal = np.random.randn(100, 50)
        compressed, gain = dynamic_range_compressor(signal, threshold=0.5, ratio=4.0)
        
        assert compressed.shape == signal.shape
        assert gain.shape == signal.shape


class TestAnalyzeCompression:
    
    def test_statistics_keys(self):
        """Verify all expected statistics are returned"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        compressed, gain = dynamic_range_compressor(signal, threshold=0.5, ratio=4.0)
        stats = analyze_compression(signal, compressed, gain)
        
        expected_keys = {
            'peak_reduction_db', 'avg_reduction_db', 'original_peak',
            'compressed_peak', 'compression_percentage', 'samples_compressed',
            'total_samples'
        }
        assert set(stats.keys()) == expected_keys
    
    def test_no_compression_stats(self):
        """Stats should reflect no compression for quiet signals"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000)) * 0.3
        compressed, gain = dynamic_range_compressor(signal, threshold=0.5, ratio=4.0)
        stats = analyze_compression(signal, compressed, gain)
        
        assert stats['compression_percentage'] == 0.0
        assert stats['samples_compressed'] == 0
        assert stats['peak_reduction_db'] >= -0.01


class TestUtilityFunctions:
    
    def test_db_to_linear_conversion(self):
        """Test dB to linear conversion"""
        assert db_to_linear(0) == 1.0
        assert abs(db_to_linear(20) - 10.0) < 0.01
        assert abs(db_to_linear(-20) - 0.1) < 0.01
    
    def test_linear_to_db_conversion(self):
        """Test linear to dB conversion"""
        assert abs(linear_to_db(1.0) - 0.0) < 0.01
        assert abs(linear_to_db(10.0) - 20.0) < 0.01
        assert abs(linear_to_db(0.1) - (-20.0)) < 0.01
    
    def test_roundtrip_conversion(self):
        """Test roundtrip dB <-> linear conversion"""
        values = [0.1, 0.5, 1.0, 2.0, 10.0]
        for val in values:
            roundtrip = db_to_linear(linear_to_db(val))
            assert abs(roundtrip - val) < 0.01


class TestRealWorldScenarios:
    
    def test_amplitude_modulated_signal(self):
        """Test with amplitude modulated signal (like OFDM)"""
        t = np.linspace(0, 1, 1000)
        carrier = np.sin(2 * np.pi * 10 * t)
        modulation = 1.0 + 0.5 * np.sin(2 * np.pi * 1 * t)
        signal = carrier * modulation
        
        compressed, gain = dynamic_range_compressor(signal, threshold=0.5, ratio=4.0)
        stats = analyze_compression(signal, compressed, gain)
        
        assert stats['compressed_peak'] <= 0.75
        assert stats['compression_percentage'] > 0
    
    def test_peak_flattening(self):
        """Verify peaks are flattened but not squared off"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000)) * 1.5
        compressed, gain = dynamic_range_compressor(
            signal, 
            threshold=0.5, 
            ratio=4.0,
            knee_width=0.1,
            use_soft_knee=True
        )
        
        assert np.max(np.abs(compressed)) < np.max(np.abs(signal))
        
        diff = np.diff(compressed)
        assert not np.any(np.abs(diff) > 0.5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
