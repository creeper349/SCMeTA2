"""Importable workflow examples for SCMeTA2."""
from .processing import cwt_peaks, gaussian_eic, mad_noise, smooth

PLUGIN_ID = "spectral_tools"
PLUGIN_VERSION = "1.0"


def label(zh, en):
    return {"zh_CN": zh, "en": en}


def register(plugin):
    plugin.algorithm("eic", "gaussian", gaussian_eic, label=label("高斯加权平均", "Gaussian weighted mean"), parameters={
        "sigma_ppm": {"label": label("高斯标准差 (ppm)", "Gaussian SD (ppm)"),
                      "type": "float", "default": 3.0, "min": 0.01},
    })
    plugin.algorithm("peak_picker", "cwt", cwt_peaks, label=label("连续小波提峰", "Continuous wavelet peaks"), parameters={
        "max_width": {"label": label("最大小波宽度（采样点）", "Max. wavelet width (samples)"),
                      "type": "int", "default": 6, "min": 2, "max": 32},
        "min_snr": {"label": label("小波信噪比下限", "Min. wavelet SNR"), "type": "float", "default": 1.0, "min": 0.0},
        "prominence": {"label": label("最低峰突出度（相对最高峰）", "Min. relative prominence"),
                       "type": "float", "default": 0.0001, "min": 0.0, "max": 1.0},
    })
    plugin.algorithm("noise", "mad", mad_noise, label=label("背景中位绝对偏差 (MAD)", "Background MAD"), parameters={
        "floor": {"label": label("最低噪声强度", "Noise floor"), "type": "float", "default": 1.0, "min": 0.0},
    })
    plugin.workflow_node("smooth", smooth, label=label("平滑叠加谱", "Smooth summed spectrum"),
                         inputs={"spectrum": "spectrum"}, output="spectrum", parameters={
        "sigma": {"label": label("平滑标准差（采样点）", "Smoothing SD (samples)"),
                  "type": "float", "default": 1.0, "min": 0.01, "max": 20.0},
    })
