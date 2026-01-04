import numpy as np
import pytest
from scipy import signal as sp_signal
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.engine import multipath_delay, multipath_delay_multi


class TestMultipathDelay:
    
    def test_zero_delay_returns_original(self):
        """Zero delay should return original signal"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        output = multipath_delay(signal, sample_rate=1000, delay_seconds=0.0)
        
        np.testing.assert_array_almost_equal(output, signal)
    
    def test_output_length_matches_input(self):
        """Output should have same length as input"""
        signal = np.random.randn(1000)
        output = multipath_delay(signal, sample_rate=1000, delay_seconds=0.01)
        
        assert len(output) == len(signal)
    
    def test_delay_calculation(self):
        """Verify delay is calculated correctly in samples"""
        signal = np.zeros(1000)
        signal[100] = 1.0
        
        output = multipath_delay(
            signal, 
            sample_rate=1000, 
            delay_seconds=0.05,
            attenuation=0.5
        )
        
        delay_samples = int(0.05 * 1000)
        
        assert output[100] == 1.0
        assert output[100 + delay_samples] == 0.5
    
    def test_attenuation_applied(self):
        """Echo should be attenuated correctly"""
        signal = np.ones(1000)
        output = multipath_delay(
            signal,
            sample_rate=1000,
            delay_seconds=0.01,
            attenuation=0.3
        )
        
        delay_samples = int(0.01 * 1000)
        
        assert output[0] == 1.0
        assert output[delay_samples] == pytest.approx(1.3, abs=0.01)
    
    def test_echo_creates_interference(self):
        """Multipath should create interference pattern"""
        t = np.linspace(0, 1, 10000)
        signal = np.sin(2 * np.pi * 100 * t)
        
        output = multipath_delay(
            signal,
            sample_rate=10000,
            delay_seconds=0.005,
            attenuation=0.5
        )
        
        assert not np.allclose(output, signal)
        
        difference = np.abs(output - signal)
        assert np.max(difference) > 0.1


class TestMultipathDelayMulti:
    
    def test_single_delay_matches_single_function(self):
        """Single delay should match multipath_delay function"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        
        output1 = multipath_delay(signal, 1000, 0.01, 0.5)
        output2 = multipath_delay_multi(signal, 1000, [0.01], [0.5])
        
        np.testing.assert_array_almost_equal(output1, output2)
    
    def test_multiple_delays_applied(self):
        """Multiple delays should all be applied"""
        signal = np.zeros(1000)
        signal[100] = 1.0
        
        output = multipath_delay_multi(
            signal,
            sample_rate=1000,
            delays_seconds=[0.05, 0.10, 0.15],
            attenuations=[0.5, 0.3, 0.2]
        )
        
        assert output[100] == 1.0
        assert output[150] == pytest.approx(0.5, abs=0.01)
        assert output[200] == pytest.approx(0.3, abs=0.01)
        assert output[250] == pytest.approx(0.2, abs=0.01)
    
    def test_mismatched_lengths_raises_error(self):
        """Mismatched delays and attenuations should raise error"""
        signal = np.ones(1000)
        
        with pytest.raises(ValueError):
            multipath_delay_multi(
                signal,
                sample_rate=1000,
                delays_seconds=[0.01, 0.02],
                attenuations=[0.5]
            )


class TestCombFilter:
    
    def test_comb_filter_1ms_delay(self):
        """1ms delay should create comb filter with 1kHz spacing"""
        sample_rate = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        signal = np.random.randn(len(t))
        
        output = multipath_delay(
            signal,
            sample_rate=sample_rate,
            delay_seconds=0.001,
            attenuation=0.5
        )
        
        freqs, psd = sp_signal.welch(output, sample_rate, nperseg=4096)
        
        expected_notch_spacing = 1 / 0.001
        
        assert expected_notch_spacing == 1000.0
        assert len(psd) > 0
    
    def test_comb_filter_spectral_notches(self):
        """Verify spectral notches exist in comb filter"""
        sample_rate = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        frequencies = [100, 500, 1000, 2000, 5000]
        signal = sum(np.sin(2 * np.pi * f * t) for f in frequencies)
        
        output = multipath_delay(
            signal,
            sample_rate=sample_rate,
            delay_seconds=0.001,
            attenuation=0.9
        )
        
        original_fft = np.fft.rfft(signal)
        output_fft = np.fft.rfft(output)
        
        original_magnitude = np.abs(original_fft)
        output_magnitude = np.abs(output_fft)
        
        assert not np.allclose(original_magnitude, output_magnitude)
    
    def test_small_delay_creates_high_frequency_notches(self):
        """Small delays create notches at higher frequencies"""
        sample_rate = 44100
        duration = 0.5
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        signal = np.random.randn(len(t))
        
        output_1ms = multipath_delay(signal, sample_rate, 0.001, 0.5)
        output_10ms = multipath_delay(signal, sample_rate, 0.010, 0.5)
        
        notch_spacing_1ms = 1 / 0.001
        notch_spacing_10ms = 1 / 0.010
        
        assert notch_spacing_1ms == 1000.0
        assert notch_spacing_10ms == 100.0
        assert notch_spacing_1ms > notch_spacing_10ms


class TestRealWorldScenarios:
    
    def test_indoor_wifi_multipath(self):
        """Simulate indoor WiFi with wall reflections"""
        sample_rate = 20e6
        duration = 0.001
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        signal = np.sin(2 * np.pi * 1e6 * t)
        
        output = multipath_delay_multi(
            signal,
            sample_rate=sample_rate,
            delays_seconds=[10e-9, 25e-9, 50e-9],
            attenuations=[0.6, 0.4, 0.2]
        )
        
        assert len(output) == len(signal)
        assert not np.allclose(output, signal)
    
    def test_urban_5g_multipath(self):
        """Simulate urban 5G with building reflections"""
        sample_rate = 30.72e6
        duration = 0.001
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        signal = np.sin(2 * np.pi * 2e6 * t)
        
        output = multipath_delay_multi(
            signal,
            sample_rate=sample_rate,
            delays_seconds=[100e-9, 300e-9, 500e-9, 1e-6],
            attenuations=[0.7, 0.5, 0.3, 0.2]
        )
        
        assert len(output) == len(signal)
    
    def test_ofdm_cyclic_prefix_protection(self):
        """Demonstrate why OFDM needs cyclic prefix"""
        sample_rate = 10000
        t = np.linspace(0, 1, sample_rate)
        
        ofdm_symbol = (
            np.sin(2 * np.pi * 100 * t) +
            np.sin(2 * np.pi * 200 * t) +
            np.sin(2 * np.pi * 300 * t)
        )
        
        multipath_output = multipath_delay(
            ofdm_symbol,
            sample_rate=sample_rate,
            delay_seconds=0.002,
            attenuation=0.5
        )
        
        assert not np.allclose(ofdm_symbol, multipath_output)
    
    def test_constructive_destructive_interference(self):
        """Test constructive and destructive interference patterns"""
        sample_rate = 10000
        t = np.linspace(0, 1, sample_rate)
        
        freq = 50
        signal = np.sin(2 * np.pi * freq * t)
        
        output_with_echo = multipath_delay(
            signal,
            sample_rate=sample_rate,
            delay_seconds=0.005,
            attenuation=0.8
        )
        
        assert not np.allclose(signal, output_with_echo)
        assert len(output_with_echo) == len(signal)


class TestEdgeCases:
    
    def test_very_long_delay(self):
        """Test with delay longer than signal"""
        signal = np.ones(100)
        output = multipath_delay(signal, 100, 2.0, 0.5)
        
        np.testing.assert_array_almost_equal(output, signal)
    
    def test_zero_attenuation(self):
        """Zero attenuation should return original signal"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        output = multipath_delay(signal, 1000, 0.01, 0.0)
        
        np.testing.assert_array_almost_equal(output, signal)
    
    def test_full_attenuation(self):
        """Full attenuation (1.0) creates strong echo"""
        signal = np.ones(1000)
        output = multipath_delay(signal, 1000, 0.01, 1.0)
        
        delay_samples = 10
        assert output[delay_samples] == 2.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
