import numpy as np
from scipy import signal as sp_signal
import matplotlib.pyplot as plt
from typing import Optional


def compute_stft(
    signal: np.ndarray,
    sample_rate: float,
    window: str = 'hann',
    nperseg: int = 1024,
    noverlap: Optional[int] = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Short-Time Fourier Transform (STFT) of a signal.
    
    STFT reveals how frequency content changes over time - essential for
    radar (tracking moving objects) and communications (time-varying channels).
    
    Algorithm Steps:
    1. Windowing: Slice signal into small pieces (nperseg samples)
    2. Tapering: Apply window function (Hann/Hamming) to reduce spectral leakage
    3. FFT: Perform FFT on each windowed segment
    4. Slide: Move window forward (with overlap) and repeat
    5. Matrix: Stack FFT results to create 2D time-frequency representation
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal
    sample_rate : float
        Sampling rate in Hz
    window : str
        Window function ('hann', 'hamming', 'blackman', etc.)
    nperseg : int
        Length of each segment (window size)
    noverlap : int, optional
        Number of overlapping samples. Default is nperseg // 2 (50% overlap)
    
    Returns
    -------
    frequencies : np.ndarray
        Array of frequency bins (Hz)
    times : np.ndarray
        Array of time bins (seconds)
    spectrogram : np.ndarray
        2D array of STFT magnitude (frequency x time)
    
    Notes
    -----
    Window functions reduce spectral leakage by tapering signal edges to zero.
    50% overlap is standard for good time-frequency resolution trade-off.
    
    Real-World Application:
    - Radar: Track Doppler shift to measure vehicle speed
    - 5G: Detect time-varying channel conditions
    - WiFi: Identify interference patterns over time
    """
    
    if noverlap is None:
        noverlap = nperseg // 2
    
    frequencies, times, stft_result = sp_signal.stft(
        signal,
        fs=sample_rate,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap
    )
    
    spectrogram = np.abs(stft_result)
    
    return frequencies, times, spectrogram


def plot_spectrogram(
    frequencies: np.ndarray,
    times: np.ndarray,
    spectrogram: np.ndarray,
    title: str = "STFT Spectrogram",
    save_path: Optional[str] = None,
    show: bool = True,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None
) -> plt.Figure:
    """
    Visualize STFT spectrogram as a time-frequency heatmap.
    
    Parameters
    ----------
    frequencies : np.ndarray
        Frequency bins from STFT
    times : np.ndarray
        Time bins from STFT
    spectrogram : np.ndarray
        STFT magnitude matrix
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    show : bool
        Whether to display the plot
    vmin, vmax : float, optional
        Color scale limits (dB)
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure
    """
    
    spectrogram_db = 20 * np.log10(spectrogram + 1e-10)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    mesh = ax.pcolormesh(
        times,
        frequencies,
        spectrogram_db,
        shading='gouraud',
        cmap='viridis',
        vmin=vmin,
        vmax=vmax
    )
    
    ax.set_ylabel('Frequency (Hz)')
    ax.set_xlabel('Time (s)')
    ax.set_title(title)
    
    cbar = plt.colorbar(mesh, ax=ax)
    cbar.set_label('Magnitude (dB)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    
    return fig


def generate_chirp(
    duration: float,
    sample_rate: float,
    f0: float,
    f1: float,
    method: str = 'linear'
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a chirp signal (frequency sweep).
    
    A chirp appears as a diagonal line in STFT, proving the analyzer
    can track frequency changes over time.
    
    Parameters
    ----------
    duration : float
        Signal duration in seconds
    sample_rate : float
        Sampling rate in Hz
    f0 : float
        Starting frequency in Hz
    f1 : float
        Ending frequency in Hz
    method : str
        Chirp method ('linear', 'quadratic', 'logarithmic', 'hyperbolic')
    
    Returns
    -------
    t : np.ndarray
        Time array
    chirp : np.ndarray
        Chirp signal
    
    Notes
    -----
    Linear chirp: frequency increases linearly with time
    In STFT, appears as diagonal line from (0, f0) to (duration, f1)
    """
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    chirp = sp_signal.chirp(t, f0=f0, f1=f1, t1=duration, method=method)
    
    return t, chirp


def analyze_signal_stft(
    signal: np.ndarray,
    sample_rate: float,
    window: str = 'hann',
    nperseg: int = 1024
) -> dict:
    """
    Perform complete STFT analysis and return key metrics.
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal
    sample_rate : float
        Sampling rate in Hz
    window : str
        Window function
    nperseg : int
        Segment length
    
    Returns
    -------
    dict with keys:
        - frequencies: frequency bins
        - times: time bins
        - spectrogram: magnitude matrix
        - peak_frequency_vs_time: dominant frequency at each time
        - spectral_centroid_vs_time: spectral centroid over time
    """
    
    frequencies, times, spectrogram = compute_stft(
        signal, sample_rate, window, nperseg
    )
    
    peak_freq_indices = np.argmax(spectrogram, axis=0)
    peak_frequency_vs_time = frequencies[peak_freq_indices]
    
    freq_weights = frequencies[:, np.newaxis]
    spectral_centroid = np.sum(freq_weights * spectrogram, axis=0) / (np.sum(spectrogram, axis=0) + 1e-10)
    
    return {
        'frequencies': frequencies,
        'times': times,
        'spectrogram': spectrogram,
        'peak_frequency_vs_time': peak_frequency_vs_time,
        'spectral_centroid_vs_time': spectral_centroid
    }
