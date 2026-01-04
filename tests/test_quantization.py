import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.engine import linear_quantization, calculate_snr


class TestLinearQuantization:
    
    def test_quantization_creates_staircase(self):
        """Quantized signal should have discrete levels (staircase)"""
        signal = np.linspace(-1.0, 1.0, 1000)
        quantized, noise = linear_quantization(signal, bit_depth=4)
        
        unique_values = len(np.unique(np.round(quantized, 6)))
        expected_levels = 2 ** 4
        
        assert unique_values <= expected_levels
        assert unique_values > 1
    
    def test_quantization_noise_exists(self):
        """Quantization should introduce error (noise)"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        quantized, noise = linear_quantization(signal, bit_depth=4)
        
        assert not np.allclose(signal, quantized)
        assert np.any(noise != 0)
    
    def test_higher_bits_less_noise(self):
        """Higher bit depth should result in less quantization noise"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        
        _, noise_4bit = linear_quantization(signal, bit_depth=4)
        _, noise_8bit = linear_quantization(signal, bit_depth=8)
        _, noise_12bit = linear_quantization(signal, bit_depth=12)
        
        noise_power_4 = np.mean(noise_4bit ** 2)
        noise_power_8 = np.mean(noise_8bit ** 2)
        noise_power_12 = np.mean(noise_12bit ** 2)
        
        assert noise_power_4 > noise_power_8
        assert noise_power_8 > noise_power_12
    
    def test_signal_range_preserved(self):
        """Quantized signal should stay within [-1, 1] range"""
        signal = np.random.randn(1000) * 0.5
        signal = np.clip(signal, -1.0, 1.0)
        
        quantized, _ = linear_quantization(signal, bit_depth=8)
        
        assert np.max(quantized) <= 1.0
        assert np.min(quantized) >= -1.0
    
    def test_4bit_has_16_levels(self):
        """4-bit quantization should produce approximately 16 levels"""
        signal = np.linspace(-1.0, 1.0, 1000)
        quantized, _ = linear_quantization(signal, bit_depth=4)
        
        unique_levels = len(np.unique(np.round(quantized, 6)))
        
        assert 14 <= unique_levels <= 16
    
    def test_8bit_has_256_levels(self):
        """8-bit quantization should produce approximately 256 levels"""
        signal = np.linspace(-1.0, 1.0, 10000)
        quantized, _ = linear_quantization(signal, bit_depth=8)
        
        unique_levels = len(np.unique(np.round(quantized, 6)))
        
        assert 250 <= unique_levels <= 256
    
    def test_quantization_noise_is_difference(self):
        """Quantization noise should equal original - quantized"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        quantized, noise = linear_quantization(signal, bit_depth=8)
        
        expected_noise = signal - quantized
        np.testing.assert_array_almost_equal(noise, expected_noise)
    
    def test_dc_signal_quantization(self):
        """DC (constant) signal should quantize to nearest level"""
        signal = np.ones(1000) * 0.5
        quantized, noise = linear_quantization(signal, bit_depth=8)
        
        assert len(np.unique(quantized)) == 1
        assert np.abs(np.mean(quantized) - 0.5) < 0.01


class TestCalculateSNR:
    
    def test_snr_calculation(self):
        """SNR should be calculated correctly"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        noise = np.random.randn(1000) * 0.01
        
        snr = calculate_snr(signal, noise)
        
        assert snr > 0
        assert snr < 100
    
    def test_snr_improves_with_bit_depth(self):
        """SNR should improve by ~6 dB per bit"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        
        _, noise_4bit = linear_quantization(signal, bit_depth=4)
        _, noise_8bit = linear_quantization(signal, bit_depth=8)
        
        snr_4bit = calculate_snr(signal, noise_4bit)
        snr_8bit = calculate_snr(signal, noise_8bit)
        
        snr_improvement = snr_8bit - snr_4bit
        
        assert 20 < snr_improvement < 30
    
    def test_zero_noise_infinite_snr(self):
        """Zero noise should result in infinite SNR"""
        signal = np.ones(1000)
        noise = np.zeros(1000)
        
        snr = calculate_snr(signal, noise)
        
        assert np.isinf(snr)
    
    def test_high_noise_low_snr(self):
        """High noise should result in low SNR"""
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000))
        noise = np.random.randn(1000) * 2.0
        
        snr = calculate_snr(signal, noise)
        
        assert snr < 0


class TestRealWorldScenarios:
    
    def test_adc_simulation_4bit(self):
        """Simulate 4-bit ADC (16 levels)"""
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 10 * t)
        
        quantized, noise = linear_quantization(signal, bit_depth=4)
        snr = calculate_snr(signal, noise)
        
        expected_snr = 6.02 * 4 + 1.76
        
        assert 20 < snr < 30
        assert abs(snr - expected_snr) < 5
    
    def test_adc_simulation_8bit(self):
        """Simulate 8-bit ADC (256 levels)"""
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 10 * t)
        
        quantized, noise = linear_quantization(signal, bit_depth=8)
        snr = calculate_snr(signal, noise)
        
        expected_snr = 6.02 * 8 + 1.76
        
        assert 45 < snr < 55
        assert abs(snr - expected_snr) < 5
    
    def test_adc_simulation_12bit(self):
        """Simulate 12-bit ADC (4096 levels) - typical for 5G/WiFi"""
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 10 * t)
        
        quantized, noise = linear_quantization(signal, bit_depth=12)
        snr = calculate_snr(signal, noise)
        
        expected_snr = 6.02 * 12 + 1.76
        
        assert 70 < snr < 80
        assert abs(snr - expected_snr) < 5
    
    def test_ofdm_like_signal_quantization(self):
        """Test with OFDM-like multi-carrier signal"""
        t = np.linspace(0, 1, 1000)
        signal = (
            np.sin(2 * np.pi * 5 * t) +
            np.sin(2 * np.pi * 10 * t) +
            np.sin(2 * np.pi * 15 * t)
        ) / 3.0
        
        quantized, noise = linear_quantization(signal, bit_depth=8)
        
        assert np.max(np.abs(quantized)) <= 1.0
        assert np.any(noise != 0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
